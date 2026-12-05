"""Shared by the pipeline steps: loading the step-2 embeddings and preparing the vectors."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-12)


def load(folder: Path):
    panel, caption = np.load(folder / "panel_emb.npy"), np.load(folder / "caption_emb.npy")
    with open(folder / "index.jsonl", encoding="utf-8") as f:
        index = [json.loads(line) for line in f]
    return {"panel": panel, "caption": caption, "joint": unit(np.concatenate([panel, caption], axis=1))}, index


def whiten(x: np.ndarray, dims: int) -> np.ndarray:
    return unit(PCA(n_components=dims, whiten=True, random_state=0).fit_transform(x))


def remove_book_mean(x: np.ndarray, book_ids: np.ndarray) -> np.ndarray:
    out = x.copy()
    for b in np.unique(book_ids):
        out[book_ids == b] -= x[book_ids == b].mean(axis=0)
    return out


def kmeans(x: np.ndarray, k: int) -> np.ndarray:
    """k-means cluster of every row. On one thread: with several, the result can change from run to run."""
    with threadpool_limits(limits=1):
        return KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(x)
