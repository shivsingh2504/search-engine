import Papa from 'papaparse';
import { asyncBufferFromBlob, parquetReadObjects } from 'hyparquet';

export type Row = Record<string, unknown>;
export type SearchRecord = { id: string; text: string; metadata: Row; row: number };

export async function readDataset(file: File): Promise<Row[]> {
  const ext = file.name.toLowerCase().split('.').pop();
  if (ext === 'csv') {
    const text = await file.text();
    const parsed = Papa.parse<Row>(text, { header: true, skipEmptyLines: 'greedy', dynamicTyping: true });
    if (parsed.errors.length) throw new Error(`CSV row ${parsed.errors[0].row ?? ''}: ${parsed.errors[0].message}`);
    return parsed.data.filter((row) => Object.values(row).some((value) => value !== null && value !== undefined && String(value).trim()));
  }
  if (ext === 'jsonl') {
    const lines = (await file.text()).split(/\r?\n/).filter((line) => line.trim());
    return lines.map((line, i) => {
      try { const value: unknown = JSON.parse(line); if (!value || Array.isArray(value) || typeof value !== 'object') throw new Error('Expected an object.'); return value as Row; }
      catch (error) { throw new Error(`Invalid JSON on line ${i + 1}: ${error instanceof Error ? error.message : error}`); }
    });
  }
  if (ext === 'parquet') {
    const fileBuffer = asyncBufferFromBlob(file);
    return await parquetReadObjects({ file: fileBuffer }) as Row[];
  }
  throw new Error('Choose a CSV, JSONL, or Parquet file.');
}

export const scalarText = (value: unknown): string => {
  if (value === null || value === undefined) return '';
  if (typeof value === 'number' && !Number.isFinite(value)) return '';
  if (typeof value === 'string' && ['nan', 'none', 'null'].includes(value.trim().toLowerCase())) return '';
  if (typeof value === 'object') {
    if (Array.isArray(value)) return value.map(scalarText).filter(Boolean).join(' ');
    return Object.entries(value as Row).map(([key, item]) => { const text = scalarText(item); return text ? `${key}: ${text}` : ''; }).filter(Boolean).join(' ');
  }
  return String(value).replace(/\s+/g, ' ').trim();
};

export function suggestColumns(rows: Row[], columns: string[]): { text: string[]; id: string } {
  let id = '';
  let fallback = '';
  const text: string[] = [];
  for (const col of columns) {
    const values = rows.slice(0, 200).map((row) => scalarText(row[col]));
    const filled = values.filter(Boolean);
    if (!filled.length) continue;
    const unique = new Set(values).size === values.length;
    if (!id && unique && /(^|_)(id|asin|sku|key|uuid|code)s?($|_)/i.test(col)) { id = col; continue; }
    const numeric = filled.every((v) => Number.isFinite(Number(v)));
    if (!fallback && unique && !numeric && values.every((v) => !v || v.split(/\s+/).length === 1)) { fallback = col; continue; }
    const urlRate = filled.filter((v) => /^https?:\/\//i.test(v)).length / filled.length;
    const avgWords = filled.reduce((n, v) => n + v.split(/\s+/).length, 0) / filled.length;
    if (!numeric && urlRate < 0.5 && !filled.slice(0, 5).join(' ').slice(0, 2000).includes('http') && avgWords >= 2) text.push(col);
  }
  return { text, id: id || fallback };
}

export function makeRecords(rows: Row[], textColumns: string[], idColumn: string): SearchRecord[] {
  return rows.flatMap((row, rowIndex) => {
    const fields = textColumns.map((col) => {
      const value = scalarText(row[col]);
      const label = col.replace(/[_-]+/g, ' ').replace(/\b\w/g, (letter) => letter.toUpperCase()).trim();
      return value ? `${label}: ${value}` : '';
    }).filter(Boolean);
    if (!fields.length) return [];
    const id = idColumn ? scalarText(row[idColumn]) || String(rowIndex) : String(rowIndex);
    return [{ id, text: fields.join(' '), metadata: { ...row }, row: rowIndex }];
  });
}
