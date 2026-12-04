#!/usr/bin/env python3
"""Pipeline step 1: extract story panels and their captions from lianhuanhua page scans.

Each page scan is sent once (downscaled) to a vision-language model behind an
OpenAI-compatible endpoint (e.g. `vllm serve Qwen/Qwen3-VL-8B-Instruct`). The
model classifies the page and, for a story page (a drawn picture with its
printed caption), returns the picture's bounding box and the caption. Only story pages are kept; the picture is cropped from the
full-resolution original.

Output layout (under --out):
    panels.jsonl                one record per story page: book, page, number, caption, bbox, crop, file
    crops/<book>/<page>.jpg     the page's picture, downscaled to --crop-short-side (bbox stays in scan pixels)
    skipped.jsonl               pages that are not story pages (kept only so reruns skip them)
    errors.jsonl                pages that failed; they are retried on the next run
    overlay/<book>/<page>.jpg   boxes drawn on the page, for eyeballing (--overlay N)

The run is resumable: pages already in panels.jsonl or skipped.jsonl are not processed again.
"""
from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import time
from pathlib import Path

from PIL import Image, ImageDraw

PROMPT = """This is scan number {position} of a Chinese lianhuanhua (连环画, picture-story book). \
Scan 1 is normally the front cover, and a few pages of front matter follow before the story starts.

Return JSON with:
- page_type: one of
  - "story": a picture showing a scene of the story, together with a printed caption that narrates \
that scene in one or more sentences. Names, labels or a title next to a picture are not a caption.
  - "cover": front or back cover. A book title, series name, author, artist or publisher is not a caption.
  - "characters": a page introducing the characters: one or more portraits labelled with the \
characters' names or roles, with no narration.
  - "front_matter": title page, synopsis (内容提要), preface (前言), table of contents, publication data.
  - "other": a picture without a caption, text without a picture, a blank page, or a scan that shows \
only a torn strip or fragment of a page.
- bbox_2d: [x1, y1, x2, y2], a tight box around the picture only. Exclude the caption, \
the page margin and the page number.
- number: the panel number printed at the start of the caption, or null if there is none. \
Do not use the page number from the page margin.
- caption: the printed caption of the picture, without its leading panel number \
and without text that is part of the drawing itself (signs, banners).
If page_type is not "story", use [0, 0, 0, 0], null and an empty caption.

Transcribe the caption exactly as printed: keep the original characters (simplified or traditional) \
and punctuation, join lines that were wrapped, do not translate, correct or add anything. \
If a character is illegible write □."""

SCHEMA = {
    "type": "object",
    "properties": {
        "page_type": {"type": "string", "enum": ["story", "cover", "characters", "front_matter", "other"]},
        "bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4},
        "number": {"type": ["integer", "null"]},
        "caption": {"type": "string"},
    },
    "required": ["page_type", "bbox_2d", "number", "caption"],
    "additionalProperties": False,
}


def load_page(path: Path, max_side: int):
    """Return (original size, downscaled RGB image, base64 JPEG of the downscaled image)."""
    im = Image.open(path)
    full_size = im.size
    im.draft("RGB", (max_side, max_side))  # let libjpeg decode at reduced scale; much faster for 4000px scans
    im = im.convert("RGB")
    im.thumbnail((max_side, max_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=90)
    return full_size, im, base64.b64encode(buf.getvalue()).decode()


def to_pixels(bbox, coords: str, sent_size, full_size):
    """Map a model bbox to pixel coordinates of the original scan, or None if it is unusable."""
    W, H = full_size
    sx, sy = (W / 1000, H / 1000) if coords == "norm1000" else (W / sent_size[0], H / sent_size[1])
    x1, x2 = sorted((bbox[0] * sx, bbox[2] * sx))
    y1, y2 = sorted((bbox[1] * sy, bbox[3] * sy))
    x1, y1, x2, y2 = max(0, round(x1)), max(0, round(y1)), min(W, round(x2)), min(H, round(y2))
    if (x2 - x1) < 0.05 * W or (y2 - y1) < 0.05 * H:
        return None
    return [x1, y1, x2, y2]


def shrink(im: Image.Image, short_side: int) -> Image.Image:
    """Downscale so the shorter edge is short_side pixels; never enlarge. 0 keeps the size."""
    if not short_side or min(im.size) <= short_side:
        return im
    scale = short_side / min(im.size)
    return im.resize((round(im.width * scale), round(im.height * scale)), Image.LANCZOS)


def save_crop(path: Path, box, dest: Path, short_side: int):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        shrink(im.convert("RGB").crop(box), short_side).save(dest, "JPEG", quality=95)


def save_overlay(small: Image.Image, box, full_size, dest: Path):
    if box is not None:
        sx, sy = small.width / full_size[0], small.height / full_size[1]
        x1, y1, x2, y2 = box
        ImageDraw.Draw(small).rectangle([x1 * sx, y1 * sy, x2 * sx, y2 * sy], outline=(255, 0, 0), width=4)
    dest.parent.mkdir(parents=True, exist_ok=True)
    small.save(dest, "JPEG", quality=80)


def make_client(args):
    from openai import AsyncOpenAI

    return AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=300, max_retries=3)


async def call_vlm(client, model: str, image_b64: str, position: int) -> dict:
    resp = await client.chat.completions.create(
        model=model,
        temperature=0,
        max_tokens=2048,
        messages=[{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + image_b64}},
                {"type": "text", "text": PROMPT.format(position=position)},
            ],
        }],
        response_format={"type": "json_schema", "json_schema": {"name": "page", "schema": SCHEMA}},
    )
    choice = resp.choices[0]
    if choice.finish_reason == "length":
        raise ValueError("output truncated at max_tokens (model probably looped)")
    return json.loads(choice.message.content)


async def process_page(client, args, book: str, path: Path, index: int):
    """Return the record of one story page, or None if the page is not a usable story page."""
    out = Path(args.out)
    full_size, small, b64 = await asyncio.to_thread(load_page, path, args.max_side)
    position = int(path.stem) if path.stem.isdigit() else index + 1  # scans are named 00001.jpg, 00002.jpg, ...
    result = await call_vlm(client, args.model, b64, position)

    record = None
    if result["page_type"] == "story":
        box = to_pixels(result["bbox_2d"], args.coords, small.size, full_size)
        caption = result["caption"].strip()
        if box is not None and caption:
            record = {
                "book": book,
                "page": path.stem,
                "number": result["number"],
                "caption": caption,
                "bbox": box,
                "crop": f"crops/{book}/{path.stem}.jpg",
                "file": str(path),
            }
            await asyncio.to_thread(save_crop, path, box, out / record["crop"], args.crop_short_side)
    if args.overlay and index % args.overlay == 0:
        box = record["bbox"] if record else None
        await asyncio.to_thread(save_overlay, small, box, full_size, out / "overlay" / book / path.name)
    return record


def append_jsonl(path: Path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def list_todo(args):
    data, out = Path(args.data), Path(args.out)
    done = set()
    for name in ("panels.jsonl", "skipped.jsonl"):
        if (out / name).exists():
            with open(out / name, encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        record = json.loads(line)
                        done.add((record["book"], record["page"]))
    books = args.books or sorted(d.name for d in data.iterdir() if d.is_dir())
    todo = []
    for book in books:
        pages = sorted((data / book).glob("*.jpg"))
        if args.pages_per_book:
            step = max(1, len(pages) // args.pages_per_book)
            pages = pages[::step][: args.pages_per_book]
        todo += [(book, p) for p in pages if (book, p.stem) not in done]
    return todo[: args.limit] if args.limit else todo


async def run(args):
    out = Path(args.out)
    todo = list_todo(args)
    print(f"{len(todo)} pages to process", flush=True)
    client = make_client(args)
    sem = asyncio.Semaphore(args.concurrency)
    stats = {"pages": 0, "story": 0, "failed": 0}
    start = time.time()

    async def worker(index, book, path):
        async with sem:
            try:
                record = await process_page(client, args, book, path, index)
            except Exception as e:  # keep going; failed pages are retried on the next run
                stats["failed"] += 1
                append_jsonl(out / "errors.jsonl", [{"book": book, "page": path.stem, "error": f"{type(e).__name__}: {e}"}])
                return
            if record:
                append_jsonl(out / "panels.jsonl", [record])
                stats["story"] += 1
            else:
                append_jsonl(out / "skipped.jsonl", [{"book": book, "page": path.stem}])
            stats["pages"] += 1
            if stats["pages"] % 200 == 0:
                rate = stats["pages"] / (time.time() - start)
                print(f"{stats['pages']}/{len(todo)} pages, {stats['story']} story, "
                      f"{stats['failed']} failed, {rate:.1f} pages/s", flush=True)

    await asyncio.gather(*(worker(i, book, path) for i, (book, path) in enumerate(todo)))
    print(f"finished: {stats['pages']} pages ({stats['story']} story, {stats['pages'] - stats['story']} skipped), "
          f"{stats['failed']} failed in {time.time() - start:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="/nobackup/proj/disk/lhcsbi/shared/data/lhh", help="directory with one folder of JPEGs per book")
    ap.add_argument("--out", default="out/extract_panels", help="output directory")
    ap.add_argument("--base-url", default="http://localhost:8000/v1", help="OpenAI-compatible endpoint of the VLM server")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--coords", choices=["norm1000", "pixel"], default="norm1000",
                    help="bbox convention of the model: 0-1000 relative (Qwen3-VL) or pixels of the image as sent")
    ap.add_argument("--max-side", type=int, default=1280, help="long side of the image sent to the model")
    ap.add_argument("--crop-short-side", type=int, default=500,
                    help="downscale crops so their shorter edge is this many pixels (0 = keep full resolution)")
    ap.add_argument("--concurrency", type=int, default=32, help="pages in flight at once")
    ap.add_argument("--books", nargs="*", help="only these book folders")
    ap.add_argument("--pages-per-book", type=int, help="only N evenly spaced pages per book (for pilot runs)")
    ap.add_argument("--limit", type=int, help="stop after N pages in total")
    ap.add_argument("--overlay", type=int, default=0, metavar="N", help="save a box overlay for every Nth page (0 = off)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
