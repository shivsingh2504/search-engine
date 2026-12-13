import { env, pipeline } from '@huggingface/transformers';

type TensorOutput = { data: ArrayLike<number>; dims: number[] };
type FeatureExtractor = (texts: string | string[], options: { pooling: 'mean'; normalize: boolean }) => Promise<TensorOutput>;
type Request = { id: number; texts: string[] };

const worker = self as unknown as {
  postMessage(message: unknown, transfer?: Transferable[]): void;
  addEventListener(type: 'message', listener: (event: MessageEvent<Request>) => void): void;
};
let extractorPromise: Promise<FeatureExtractor> | undefined;

function getExtractor(requestId: number): Promise<FeatureExtractor> {
  if (!extractorPromise) {
    env.allowLocalModels = false;
    env.useBrowserCache = true;
    worker.postMessage({ id: requestId, type: 'status', message: 'Loading MiniLM in a background worker · first use downloads the model' });
    const createPipeline = pipeline as unknown as (
      task: string,
      model: string,
      options: { dtype: string; progress_callback: (progress: { status?: string; progress?: number }) => void },
    ) => Promise<FeatureExtractor>;
    extractorPromise = createPipeline('feature-extraction', 'Xenova/all-MiniLM-L6-v2', {
      dtype: 'q8',
      progress_callback: (progress) => {
        if (progress.status === 'progress') {
          worker.postMessage({ id: requestId, type: 'status', message: `Downloading MiniLM model · ${Math.round(progress.progress ?? 0)}%` });
        }
      },
    });
  }
  return extractorPromise;
}

worker.addEventListener('message', async (event: MessageEvent<Request>) => {
  const { id, texts } = event.data;
  try {
    const extractor = await getExtractor(id);
    const chunkSize = 12;
    let dimensions = 0;
    const vectors = new Float32Array(texts.length * 384);
    for (let start = 0; start < texts.length; start += chunkSize) {
      const batch = texts.slice(start, start + chunkSize);
      const tensor = await extractor(batch, { pooling: 'mean', normalize: true });
      dimensions = tensor.dims.at(-1) ?? 0;
      if (!dimensions) throw new Error('The embedding model returned an empty vector.');
      if (dimensions !== 384 && start === 0) throw new Error(`Expected 384 embedding dimensions, received ${dimensions}.`);
      const offset = start * dimensions;
      for (let i = 0; i < tensor.data.length; i++) vectors[offset + i] = tensor.data[i];
      worker.postMessage({ id, type: 'progress', done: Math.min(start + batch.length, texts.length), total: texts.length });
    }
    worker.postMessage({ id, type: 'done', buffer: vectors.buffer, count: texts.length, dimensions }, [vectors.buffer]);
  } catch (error) {
    worker.postMessage({ id, type: 'error', message: error instanceof Error ? error.message : String(error) });
  }
});
