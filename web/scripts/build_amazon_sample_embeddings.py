"""Build browser-loadable MiniLM vectors for the bundled Amazon sample.

Run from the repository root with its Python environment and dependencies:
    python web/scripts/build_amazon_sample_embeddings.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/raw/amazon_products.parquet"
OUTPUT = ROOT / "web/public/samples/amazon_product_embeddings.f32"
MANIFEST = ROOT / "web/public/samples/amazon_product_embeddings.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_COLUMNS = ["title", "features"]


def field_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, np.ndarray)):
        return " ".join(part for item in value if (part := field_text(item)))
    if isinstance(value, dict):
        return " ".join(
            f"{key}: {text}" for key, item in value.items()
            if (text := field_text(item))
        )
    text = str(value).strip()
    return "" if text.lower() in {"nan", "none", "null"} else " ".join(text.split())


def main() -> None:
    frame = pd.read_parquet(SOURCE)
    missing = set(TEXT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"Sample is missing columns: {sorted(missing)}")
    texts = [
        " ".join(f"{column.title()}: {value}" for column in TEXT_COLUMNS
                 if (value := field_text(row[column])))
        for _, row in frame.iterrows()
    ]
    if any(not text for text in texts):
        raise ValueError("Every sample row must contain title or features text.")

    model = SentenceTransformer(MODEL)
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True,
                           normalize_embeddings=True, convert_to_numpy=True)
    vectors = np.asarray(vectors, dtype="<f4", order="C")
    OUTPUT.write_bytes(vectors.tobytes())
    MANIFEST.write_text(json.dumps({
        "model": MODEL,
        "rows": int(vectors.shape[0]),
        "dimensions": int(vectors.shape[1]),
        "text_columns": TEXT_COLUMNS,
        "dtype": "float32-le",
        "file": OUTPUT.name,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {vectors.shape[0]} x {vectors.shape[1]} vectors to {OUTPUT}")


if __name__ == "__main__":
    main()
