#!/usr/bin/env python3
"""Analysis of the step-2 embeddings: how spread out are they, and how much of
their structure is just "which book"?

For panels, captions and both joined, it reports

  spread    mean cosine similarity of random pairs (1 = everything looks the same to
            the model) and the effective number of dimensions the data occupies.
            With --reference, the same numbers for a set of general photos.
  book      share of each item's 10 nearest neighbours that come from its own book,
            and how pure k-means clusters are with respect to books.
  story     how often two consecutive panels are closer than two random panels of
            the same book (0.5 = no better than chance).

under three treatments of the vectors:

  raw            as the model produced them
  whitened       centred and whitened on this population (PCA to --dims)
  book-centred   each book's mean removed first, then whitened

Writes stats.json and clusters.jsonl (the k-means cluster of every panel) to --out.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import normalized_mutual_info_score

RNG = np.random.default_rng(0)


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def load(folder: Path):
    panel, caption = np.load(folder / "panel_emb.npy"), np.load(folder / "caption_emb.npy")
    with open(folder / "index.jsonl", encoding="utf-8") as f:
        index = [json.loads(line) for line in f]
    return {"panel": panel, "caption": caption, "joint": unit(np.concatenate([panel, caption], axis=1))}, index


def spread(x: np.ndarray, pairs: int = 200_000) -> dict:
    i, j = RNG.integers(0, len(x), pairs), RNG.integers(0, len(x), pairs)
    keep = i != j
    cos = np.einsum("ij,ij->i", x[i[keep]], x[j[keep]])
    ev = np.linalg.eigvalsh(np.cov(x, rowvar=False)).clip(0)[::-1]
    return {
        "mean_cosine": float(cos.mean()),
        "effective_dims": float(ev.sum() ** 2 / (ev ** 2).sum()),
        "dims_for_90pct_variance": int(np.searchsorted(np.cumsum(ev) / ev.sum(), 0.9) + 1),
    }


def whiten(x: np.ndarray, dims: int) -> np.ndarray:
    return unit(PCA(n_components=dims, whiten=True, random_state=0).fit_transform(x))


def remove_book_mean(x: np.ndarray, book_ids: np.ndarray) -> np.ndarray:
    out = x.copy()
    for b in np.unique(book_ids):
        out[book_ids == b] -= x[book_ids == b].mean(axis=0)
    return out


def same_book_neighbours(x: np.ndarray, book_ids: np.ndarray, k: int = 10) -> float:
    hits = 0
    for start in range(0, len(x), 2048):
        sims = x[start:start + 2048] @ x.T
        sims[np.arange(sims.shape[0]), np.arange(start, start + sims.shape[0])] = -np.inf  # not itself
        nn = np.argpartition(-sims, k, axis=1)[:, :k]
        hits += (book_ids[nn] == book_ids[start:start + sims.shape[0], None]).sum()
    return float(hits / (len(x) * k))


def adjacent_closer(x: np.ndarray, book_ids: np.ndarray, pages: np.ndarray) -> float:
    """P(consecutive panels are more similar than a random pair from the same book)."""
    order = np.lexsort((pages, book_ids))
    a, b = order[:-1], order[1:]
    ok = (book_ids[a] == book_ids[b]) & (pages[b] - pages[a] == 1)
    a, b = a[ok], b[ok]
    members = {bid: np.flatnonzero(book_ids == bid) for bid in np.unique(book_ids)}
    r = np.array([RNG.choice(members[book_ids[i]]) for i in a])
    ok = (r != a) & (r != b)
    adj, rand = np.einsum("ij,ij->i", x[a], x[b])[ok], np.einsum("ij,ij->i", x[a], x[r])[ok]
    return float((adj > rand).mean())


def kmeans_vs_book(x: np.ndarray, book_ids: np.ndarray, k: int):
    labels = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(x)
    top_share, books_needed = [], []
    for c in range(k):
        counts = np.array(sorted(Counter(book_ids[labels == c]).values(), reverse=True))
        top_share.append(counts[0] / counts.sum())
        books_needed.append(int(np.searchsorted(np.cumsum(counts) / counts.sum(), 0.5) + 1))
    return labels, {
        "nmi_with_book": float(normalized_mutual_info_score(book_ids, labels)),
        "median_share_of_biggest_book": float(np.median(top_share)),
        "median_books_covering_half_a_cluster": float(np.median(books_needed)),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--emb", default="out/embed", help="folder written by embed.py")
    ap.add_argument("--reference", help="folder written by embed.py for a set of general image-caption pairs")
    ap.add_argument("--out", default="out/embedding_stats")
    ap.add_argument("--dims", type=int, default=256, help="dimensions kept when whitening")
    ap.add_argument("--k", type=int, default=100, help="number of k-means clusters")
    args = ap.parse_args()

    views, index = load(Path(args.emb))
    books = sorted({r["book"] for r in index})
    book_ids = np.array([books.index(r["book"]) for r in index])
    pages = np.array([int(r["page"]) for r in index])
    sizes = np.bincount(book_ids)
    chance = float((sizes * (sizes - 1)).sum() / (len(index) * (len(index) - 1)))
    stats = {"rows": len(index), "books": len(books), "same_book_neighbours_by_chance": chance, "views": {}}
    clusters = [dict(r) for r in index]

    reference = load(Path(args.reference))[0] if args.reference else {}
    for name, x in views.items():
        entry = {"spread": spread(x)}
        if name in reference:
            entry["spread_reference"] = spread(reference[name])
        treatments = {
            "raw": x,
            "whitened": whiten(x, args.dims),
            "book-centred": whiten(remove_book_mean(x, book_ids), args.dims),
        }
        for tname, t in treatments.items():
            labels, km = kmeans_vs_book(t, book_ids, args.k)
            entry[tname] = {
                "mean_cosine": spread(t)["mean_cosine"],
                "same_book_neighbours": same_book_neighbours(t, book_ids),
                "adjacent_closer_than_random_same_book": adjacent_closer(t, book_ids, pages),
                **km,
            }
            for row, label in zip(clusters, labels):
                row[f"{name}/{tname}"] = int(label)
            print(name, tname, json.dumps(entry[tname]), flush=True)
        stats["views"][name] = entry
        print(name, "spread", json.dumps({k: v for k, v in entry.items() if k.startswith("spread")}), flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    with open(out / "clusters.jsonl", "w", encoding="utf-8") as f:
        for row in clusters:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {out}/stats.json and clusters.jsonl", flush=True)


if __name__ == "__main__":
    main()
