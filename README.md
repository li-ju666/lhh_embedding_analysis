# Lianhuanhua embedding analysis

Lianhuanhua (连环画) are Chinese picture-story books: each page has one drawn panel and a printed caption. This project takes page scans of such books, pulls out every panel and its caption, embeds both with an image–text model, and clusters them to look for structure that runs across books: recurring scenes, themes and ways of telling a story.

**Explorer:** <http://liju666.com/lhh_embedding_analysis/> shows the result for 27,230 panels from 270 books: a map of all panels and, for each cluster, its pictures, captions and typical caption fragments.

## The pipeline

| Step | Script | Job file | Reads | Writes |
|---|---|---|---|---|
| 1. Extraction | `extract_panels.py` | `extract.sbatch` | page scans | `out/extract_panels/` |
| 2. Embedding | `embed.py` | `embed.sbatch` | step 1 | `out/embed/` |
| 3. Clustering | `cluster.py` | `cluster.sbatch` | step 2 | `out/cluster/clusters.jsonl` |
| 4. Web page | `explore.py` | `explore.sbatch` | steps 1–3 | `docs/data.js` |

Beside the pipeline:

- `common.py`: functions the steps share (loading embeddings, preparing vectors, k-means).
- `embedding_stats.py`: baseline numbers about the embeddings, run by `embed.sbatch` after step 2.
- `download_model.sh`: fetches model weights from Hugging Face to local disk.
- `upload_r2.py`: uploads the panel images to a Cloudflare R2 bucket for the web page.

### 1. Extraction

A vision-language model (Qwen3-VL-8B, served with vLLM) looks at every page scan. If the page is a story page, it returns the bounding box of the picture and a transcription of the caption; covers, title pages, character introductions and other front matter are skipped.

- `out/extract_panels/panels.jsonl`: one record per story page with `book`, `page`, `caption`, `bbox` (in scan pixels), `crop` and `file`.
- `out/extract_panels/crops/<book>/<page>.jpg`: the picture, scaled so its short edge is 500 pixels.

The run can be interrupted and restarted; pages already processed are skipped.

### 2. Embedding

[jina-clip-v2](https://huggingface.co/jinaai/jina-clip-v2) embeds every panel and every caption into the same 1,024-dimensional space. The model is multilingual and reads captions up to 512 tokens, so Chinese captions are not cut off.

- `out/embed/panel_emb.npy`, `caption_emb.npy`: one row per panel, same order, length 1.
- `out/embed/index.jsonl`: the book and page of each row.

### 3. Clustering

Clustering is done for three views: the pictures, the captions, and both joined (the two vectors concatenated). In each view:

1. The mean vector of each book is subtracted from its panels, so that clusters form across books and not per book.
2. The vectors are reduced to 256 dimensions and whitened (PCA).
3. Three methods are run:
   - **k-means** with 10, 20 and 50 clusters; every panel gets a cluster.
   - **DBSCAN** and **HDBSCAN** on a 10-dimensional UMAP of the same vectors. Both leave panels in sparse regions out of every cluster.

`out/cluster/clusters.jsonl` has one row per panel with its cluster under each view and method, for example `"panel/kmeans-20": 17` or `"joint/hdbscan": -1` (−1 means in no cluster).

### 4. Web page

`explore.py` lays the panels out on a 2D map (UMAP), describes every cluster (size, books, typical caption fragments) and writes `docs/data.js`. The page itself is `docs/index.html`; the two files are the whole site, and the panel images are loaded from a web address given with `--images`.

## Running it

The job files are written for one specific Slurm cluster (NAISS Arrhenius, aarch64 GPU nodes). Before using them elsewhere, change:

- the `#SBATCH -A` account and partition at the top of each `.sbatch` file,
- the paths under `/nobackup/...` in the `.sbatch` files and in `download_model.sh`,
- the `--data` default in `extract_panels.py`, or pass `--data` yourself.

The Python environments are created by the job files on first use with [uv](https://docs.astral.sh/uv/): `.venv` for step 1 (vLLM) and `.venv-embed` for steps 2–4.

Input: one folder per book, containing the page scans as JPEG files named by page number.

```
<data>/<book>/00001.jpg
<data>/<book>/00002.jpg
...
```

```bash
# once: download the model weights
./download_model.sh Qwen/Qwen3-VL-8B-Instruct
./download_model.sh jinaai/jina-clip-v2 'onnx/|pytorch_model.bin'

sbatch extract.sbatch --data <data>     # step 1; about 10 pages per second on one GPU
sbatch embed.sbatch                     # step 2, then the baseline numbers
sbatch cluster.sbatch                   # step 3
sbatch explore.sbatch --images <address the panel images are served from>   # step 4
```

To try step 1 on a few books first: `sbatch extract.sbatch --books <book> <book> --overlay 10` (the overlay option saves some pages with the detected box drawn on them).

### Publishing the explorer

1. Put the panel images online as `<address>/<book>/<page>.jpg`. `upload_r2.py <bucket>` does this for a Cloudflare R2 bucket; it needs `boto3` and the bucket's keys in `R2_ACCOUNT_ID`, `R2_ACCESS_KEY_ID` and `R2_SECRET_ACCESS_KEY`.
2. Run step 4 with `--images <address>`.
3. Serve the `docs/` folder, for example with GitHub Pages (branch `master`, folder `/docs`).

## Models and data

- jina-clip-v2 is released under CC BY-NC 4.0, which allows non-commercial use only.
- Qwen3-VL-8B-Instruct has its own licence; see its [model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).
- The page scans are not part of this repository.

Tested with Python 3.12, vLLM 0.34.0, PyTorch 2.15.0, transformers 4.57.6, scikit-learn 1.9.1 and umap-learn 0.6.0.
