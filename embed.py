#!/usr/bin/env python3
"""Pipeline step 2: embed panels and captions with an image-text model (jina-clip-v2).

Reads panels.jsonl from step 1 and writes, under --out:
    panel_emb.npy    N x D float32, L2-normalized, one row per panel
    caption_emb.npy  N x D float32, L2-normalized, same row order
    index.jsonl      book and page of each row
    meta.json        model, number of rows, dimension

Panels and captions are embedded into the same space, so a panel can be compared
with a caption. Note that the model looks at a centred square of each picture
(short edge resized to 512, sides cropped), which is how it was trained.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel


def encode_in_chunks(encode, items, batch_size: int, what: str, chunk: int = 2048) -> np.ndarray:
    out, start = [], time.time()
    for i in range(0, len(items), chunk):
        out.append(encode(items[i:i + chunk], batch_size=batch_size, show_progress_bar=False))
        done = min(i + chunk, len(items))
        print(f"{what}: {done}/{len(items)}, {done / (time.time() - start):.0f}/s", flush=True)
    return np.concatenate(out).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", default="out/extract_panels/panels.jsonl", help="panels.jsonl from step 1; crop paths are relative to its folder")
    ap.add_argument("--out", default="out/embed", help="output directory")
    ap.add_argument("--model", default="jinaai/jina-clip-v2", help="model name or local directory")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    panels = Path(args.panels)
    with open(panels, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"{len(records)} panels from {panels}", flush=True)

    model = AutoModel.from_pretrained(args.model, trust_remote_code=True, torch_dtype=torch.float32).to("cuda").eval()

    panel_emb = encode_in_chunks(model.encode_image, [str(panels.parent / r["crop"]) for r in records], args.batch_size, "panels")
    caption_emb = encode_in_chunks(model.encode_text, [r["caption"] for r in records], args.batch_size, "captions")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "panel_emb.npy", panel_emb)
    np.save(out / "caption_emb.npy", caption_emb)
    with open(out / "index.jsonl", "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps({"book": r["book"], "page": r["page"]}, ensure_ascii=False) + "\n")
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"model": args.model, "panels": str(panels), "rows": len(records), "dim": int(panel_emb.shape[1])}, f, indent=2)
    print(f"saved {panel_emb.shape} panel and {caption_emb.shape} caption embeddings to {out}", flush=True)


if __name__ == "__main__":
    main()
