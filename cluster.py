#!/usr/bin/env python3
"""Pipeline step 3: cluster the panels, the captions and both joined.

Reads the step-2 embeddings (embed.py). Per view (panel, caption, joint), each
book's mean is removed and the vectors are whitened, so that clusters form
across books rather than per book. Then three methods are run:

    kmeans-<k>   k-means for each --k; every panel gets a cluster
    dbscan       DBSCAN on a 10-dimensional UMAP of the vectors
    hdbscan      HDBSCAN on the same 10 dimensions

DBSCAN and HDBSCAN leave panels in sparse regions out of every cluster (cluster -1),
and their clusters are numbered from the biggest.

Writes --out/clusters.jsonl: one row per panel, in the order of the embeddings,
with book, page and the panel's cluster under "<view>/<method>", for example
"panel/kmeans-20" or "joint/hdbscan".
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.neighbors import NearestNeighbors

from common import kmeans, load, remove_book_mean, whiten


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", default="out/embed", help="folder written by embed.py")
    ap.add_argument("--out", default="out/cluster")
    ap.add_argument("--k", type=int, nargs="+", default=[10, 20, 50], help="numbers of k-means clusters")
    ap.add_argument("--dims", type=int, default=256, help="dimensions kept when whitening")
    args = ap.parse_args()

    views, index = load(Path(args.emb))
    books = sorted({r["book"] for r in index})
    book_ids = np.array([books.index(r["book"]) for r in index])
    rows = [dict(r) for r in index]

    for name, x in views.items():
        x = whiten(remove_book_mean(x, book_ids), args.dims)
        found = {f"kmeans-{k}": kmeans(x, k) for k in args.k}
        # Density clustering finds nothing but one big cluster in 256 dimensions, so it gets a 10-dimensional UMAP of the same vectors.
        dense = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=0).fit_transform(x)
        found["dbscan"] = dbscan(dense)
        # HDBSCAN needs no distance threshold. Clusters of at least 60 panels mostly span several books;
        # with smaller ones, caption clusters are often a scene of a single book.
        found["hdbscan"] = biggest_first(HDBSCAN(min_cluster_size=60, min_samples=15).fit_predict(dense))
        for method, labels in found.items():
            for row, label in zip(rows, labels):
                row[f"{name}/{method}"] = int(label)
            print(f"{name}/{method}: {int(labels.max()) + 1} clusters, {int((labels < 0).sum())} panels in none", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "clusters.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}/clusters.jsonl ({len(rows)} panels)", flush=True)


if __name__ == "__main__":
    main()
