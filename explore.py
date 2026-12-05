#!/usr/bin/env python3
"""Pipeline step 4: build the web page that shows the clusters.

Reads the clusters from step 3 (cluster.py), the step-2 embeddings (embed.py) and the
statistics from embedding_stats.py. Per view (panel, caption, joint) it lays every
panel out on a 2D map (UMAP of the book-centred, whitened vectors) and finds, for
each cluster, its size, its books, its place on the map and the character n-grams
that are typical for its captions. No clustering happens here.

The website is the docs/ folder: docs/index.html is the page, and this script writes
docs/data.js (map positions, clusters, captions, statistics) next to it.

The page loads the panel images from the web, as <--images>/<book>/<page>.jpg
(upload_r2.py puts them there), so index.html and data.js are the whole site.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import umap
from sklearn.feature_extraction.text import TfidfVectorizer

from common import load, remove_book_mean, whiten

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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panels", default="out/extract_panels/panels.jsonl")
    ap.add_argument("--emb", default="out/embed")
    ap.add_argument("--stats", default="out/embedding_stats")
    ap.add_argument("--out", default="docs", help="folder of the website; index.html is already there")
    ap.add_argument("--clusters", default="out/cluster/clusters.jsonl", help="file written by cluster.py")
    ap.add_argument("--images", required=True, help="web address the panel images are served from, as <address>/<book>/<page>.jpg")
    ap.add_argument("--dims", type=int, default=256, help="dimensions kept when whitening (as in cluster.py)")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.panels, encoding="utf-8") as f:
        caption = {(r["book"], r["page"]): r for r in map(json.loads, f)}
    views, index = load(Path(args.emb))
    records = [caption[(r["book"], r["page"])] for r in index]
    with open(args.clusters, encoding="utf-8") as f:
        clusters = [json.loads(line) for line in f]
    assert [(r["book"], r["page"]) for r in clusters] == [(r["book"], r["page"]) for r in index], "clusters and embeddings differ"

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
        "images": args.images.rstrip("/"),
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

        # "panel/kmeans-20" in the clusters file is the button "20" on the page; "panel/dbscan" is "dbscan"
        methods = [key.split("/", 1)[1] for key in clusters[0] if key.startswith(name + "/")]
        ks = {m.replace("kmeans-", ""): describe(np.array([row[f"{name}/{m}"] for row in clusters])) for m in methods}
        data["views"][name] = {"x": q[:, 0].round().astype(int).tolist(), "y": q[:, 1].round().astype(int).tolist(), "ks": ks}
        print(f"{name}: map and {len(ks)} clusterings done", flush=True)

    with open(out / "data.js", "w", encoding="utf-8") as f:  # a script, not JSON, so the page also opens without a server
        f.write("window.DATA=")
        json.dump(data, f, ensure_ascii=False, separators=(",", ":"))

    print(f"wrote {out}/data.js (images from {args.images})", flush=True)


if __name__ == "__main__":
    main()
