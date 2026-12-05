#!/usr/bin/env python3
"""Build an interactive explorer of the panel, caption and joint clusters.

Reads the step-2 embeddings (embed.py) and the statistics from embedding_stats.py.
Per view (panel, caption, joint) it takes the book-centred, whitened vectors, lays
every panel out on a 2D map (UMAP), clusters them with k-means for each --k and
with DBSCAN and HDBSCAN (which leave panels in sparse regions out of every cluster), and
finds the character n-grams that are typical for each cluster's captions. It also
makes a small thumbnail of every panel.

The website is the docs/ folder: docs/index.html is the page, and this script writes
docs/data.js (map positions, clusters, captions, statistics) next to it.

With --images <address> the page loads the panel images from the web, as
<address>/<book>/<page>.jpg (see upload_r2.py), and those two files are the whole
site. Without it, the images are kept next to the page (not tracked by git):
    docs/thumbs/   one thumbnail per panel
    docs/crops     link to the step-1 crops, for opening a panel at full size
and the page is viewed on the cluster by serving the folder and forwarding the port:
    python3 -m http.server 8931 --bind 127.0.0.1 --directory docs
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import umap
from PIL import Image
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

from embedding_stats import kmeans_vs_book, load, remove_book_mean, whiten

CJK_RUN = re.compile(r"[一-鿿]+")


def ngrams(text: str):
    """2- and 3-character pieces of each run of Chinese characters."""
    out = []
    for run in CJK_RUN.findall(text):
        out += [run[i:i + n] for n in (2, 3) for i in range(len(run) - n + 1)]
    return out


def typical_terms(tfidf, terms, labels: np.ndarray, k: int, top: int = 8):
    overall = np.asarray(tfidf.mean(axis=0)).ravel()
    result = []
    for c in range(k):
        score = np.asarray(tfidf[labels == c].mean(axis=0)).ravel() - overall
        chosen = []
        for i in np.argsort(-score)[:40]:
            t = terms[i]
            if not any(t in other or other in t for other in chosen):
                chosen.append(t)
            if len(chosen) == top:
                break
        result.append(chosen)
    return result


def biggest_first(labels: np.ndarray) -> np.ndarray:
    """Renumber clusters from the biggest; -1 (in no cluster) stays."""
    sizes = np.bincount(labels[labels >= 0])
    rank = np.empty(len(sizes), dtype=int)
    rank[np.argsort(-sizes)] = np.arange(len(sizes))
    return np.where(labels >= 0, rank[labels.clip(0)], -1)


def dbscan(x: np.ndarray, min_samples: int = 15, max_share: float = 0.10) -> np.ndarray:
    """DBSCAN labels (-1 = in no cluster), clusters numbered from the biggest.

    The distance threshold is the loosest one at which no cluster holds more than
    max_share of the panels: any looser and one cluster swallows most of the data.
    """
    reach = NearestNeighbors(n_neighbors=min_samples).fit(x).kneighbors(x)[0][:, -1]
    for pct in range(60, 15, -5):
        labels = DBSCAN(eps=float(np.percentile(reach, pct)), min_samples=min_samples).fit_predict(x)
        sizes = np.bincount(labels[labels >= 0])
        if len(sizes) and sizes.max() <= max_share * len(x):
            break
    return biggest_first(labels)


def make_thumb(job):
    src, dst = job
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with Image.open(src) as im:
            im = im.convert("RGB")
            im.thumbnail((320, 200), Image.LANCZOS)
            im.save(dst, "JPEG", quality=78)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", default="out/extract_panels/panels.jsonl")
    ap.add_argument("--emb", default="out/embed")
    ap.add_argument("--stats", default="out/embedding_stats")
    ap.add_argument("--out", default="docs", help="folder of the website; index.html is already there")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 20, 50], help="numbers of k-means clusters to offer")
    ap.add_argument("--images", help="web address the panel images are served from, as <address>/<book>/<page>.jpg; "
                                     "without it, thumbnails are made next to the page")
    ap.add_argument("--dims", type=int, default=256, help="dimensions kept when whitening (as in embedding_stats.py)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    panels = Path(args.panels)
    with open(panels, encoding="utf-8") as f:
        caption = {(r["book"], r["page"]): r for r in map(json.loads, f)}
    views, index = load(Path(args.emb))
    records = [caption[(r["book"], r["page"])] for r in index]

    books = sorted({r["book"] for r in index})
    book_ids = np.array([books.index(r["book"]) for r in index])
    captions = [r["caption"] for r in records]
    vectorizer = TfidfVectorizer(analyzer=ngrams, min_df=5, max_features=60000, sublinear_tf=True)
    tfidf = vectorizer.fit_transform(captions)
    terms = vectorizer.get_feature_names_out()

    data = {
        "books": books,
        "book": book_ids.tolist(),
        "page": [r["page"] for r in index],
        "caption": captions,
        "images": args.images.rstrip("/") if args.images else None,
        "views": {},
        "stats": json.load(open(Path(args.stats) / "stats.json", encoding="utf-8")),
        "meta": json.load(open(Path(args.emb) / "meta.json", encoding="utf-8")),
    }
    for name, x in views.items():
        x = whiten(remove_book_mean(x, book_ids), args.dims)
        xy = umap.UMAP(n_neighbors=30, min_dist=0.1, metric="cosine", random_state=0).fit_transform(x)
        lo, hi = np.percentile(xy, 0.2, axis=0), np.percentile(xy, 99.8, axis=0)
        q = np.clip((xy - lo) / (hi - lo), 0, 1) * 10000
        def describe(labels):
            """Size, books, typical words and map position of each cluster (label -1 = in no cluster)."""
            k = int(labels.max()) + 1
            words = typical_terms(tfidf, terms, labels, k)
            info = []
            for c in range(k):
                members = labels == c
                top_books = Counter(book_ids[members]).most_common(3)
                info.append({
                    "n": int(members.sum()),
                    "books": int(len(set(book_ids[members]))),
                    "top_books": [[books[b], int(n)] for b, n in top_books],
                    "words": words[c],
                    "cx": float(np.median(q[members, 0])),
                    "cy": float(np.median(q[members, 1])),
                })
            return {"cluster": labels.tolist(), "clusters": info}

        ks = {str(k): describe(kmeans_vs_book(x, book_ids, k)[0]) for k in args.k}
        # Density clustering finds nothing but one big cluster in 256 dimensions, so it gets a 10-dimensional UMAP of the same vectors.
        dense = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=0).fit_transform(x)
        ks["dbscan"] = describe(dbscan(dense))
        # HDBSCAN needs no distance threshold. Clusters of at least 60 panels mostly span several books;
        # with smaller ones, caption clusters are often a scene of a single book.
        ks["hdbscan"] = describe(biggest_first(HDBSCAN(min_cluster_size=60, min_samples=15).fit_predict(dense)))
        for method in ("dbscan", "hdbscan"):
            print(f"{name}: {method} found {len(ks[method]['clusters'])} clusters, "
                  f"{ks[method]['cluster'].count(-1)} panels in none", flush=True)
        data["views"][name] = {"x": q[:, 0].round().astype(int).tolist(), "y": q[:, 1].round().astype(int).tolist(), "ks": ks}
        print(f"{name}: map and clusters for k = {args.k} done", flush=True)

    with open(out / "data.js", "w", encoding="utf-8") as f:  # a script, not JSON, so the page also opens without a server
        f.write("window.DATA=")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))

    if args.images:
        print(f"wrote {out}/data.js (images from {args.images})", flush=True)
        return
    jobs = [(str(panels.parent / r["crop"]), str(out / "thumbs" / r["book"] / f"{r['page']}.jpg")) for r in records]
    with Pool(min(24, os.cpu_count() or 1)) as pool:
        for _ in pool.imap_unordered(make_thumb, jobs, chunksize=64):
            pass
    link = out / "crops"
    if not link.exists():
        link.symlink_to(os.path.relpath(panels.parent / "crops", out))
    print(f"wrote {out}/data.js and {len(jobs)} thumbnails", flush=True)


if __name__ == "__main__":
    main()
