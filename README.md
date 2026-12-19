# Session Recommender

Session-based next-item recommendation system for e-commerce, built on the
[YooChoose](https://zenodo.org/records/7412233) dataset from the
[RecSys Challenge 2015](https://recsyschallenge.com/2015/).

Given a user's click sequence within a session, the goal is to predict which
item(s) they are most likely to interact with next.

Four tiers are compared through a **single evaluation harness** (Recall@10,
MRR@10, ms/session):

| Tier | Models |
|---|---|
| Mining | Popularity, transition Rules (confidence/lift), PrefixSpan |
| ML | Session-KNN (item co-occurrence, cosine) |
| DL | GRU4Rec (PyTorch) |
| Hybrid | Per-session normalized blend, alpha tuned on validation |

The full build specification, decisions, and step-by-step plan live in
**[`PLAN.md`](PLAN.md)**.

## Dataset

YooChoose contains anonymized click and purchase events from an e-commerce
site, split by session.

| File | Columns | Rows (full dataset) |
| --- | --- | --- |
| `yoochoose-clicks.dat` | `session_id, timestamp, item_id, item_category` | ~33M |
| `yoochoose-buys.dat` | `session_id, timestamp, item_id, price, quantity` | ~1.15M |

Download into `data/raw/` (resumable with `-C -`):

```bash
# Linux / macOS
curl -L -C - "https://zenodo.org/records/7412233/files/yoochoose-clicks.dat.zip?download=1" -o yoochoose-clicks.dat.zip
curl -L -C - "https://zenodo.org/records/7412233/files/yoochoose-buys.dat.zip?download=1" -o yoochoose-buys.dat.zip
unzip yoochoose-clicks.dat.zip -d data/raw
unzip yoochoose-buys.dat.zip -d data/raw
```

```powershell
# Windows
curl.exe -L -C - "https://zenodo.org/records/7412233/files/yoochoose-clicks.dat.zip?download=1" -o yoochoose-clicks.dat.zip
curl.exe -L -C - "https://zenodo.org/records/7412233/files/yoochoose-buys.dat.zip?download=1" -o yoochoose-buys.dat.zip
Expand-Archive -Path yoochoose-clicks.dat.zip -DestinationPath data/raw -Force
Expand-Archive -Path yoochoose-buys.dat.zip   -DestinationPath data/raw -Force
```

The raw files are **not** committed (large, ignored by git).

## Project structure

```
session-recommender/
├── PLAN.md                    # single source of truth: full build plan
├── AGENTS.md                  # project memory (training-on-Colab rule)
├── project_srs.md             # original requirements / locked decisions
├── app.py                     # Streamlit demo (3 tabs, artifact-only)
├── data/
│   ├── raw/                   # .dat files (not committed)
│   └── processed/             # cleaned + split parquets (not committed)
├── notebooks/
│   ├── main.ipynb             # raw/cleaned EDA prototype
│   └── colab_training.ipynb   # ALL training runs (Google Colab, GPU)
├── src/
│   ├── clean.py               # Block A: cleaning + 1/64 slice
│   ├── features.py            # Block B: time split, encoders, features
│   ├── evaluate.py            # Block C: shared Recall@10 / MRR@10 harness
│   └── models/                # popularity, rules, prefixspan, sknn, gru4rec, hybrid
├── artifacts/                 # metrics/stats JSONs + model binaries (binaries ignored)
├── outputs/plots/             # saved EDA/result plots (committed)
└── requirements.txt
```

## Setup (local)

Local environment is for data prep and the app only — **all training runs on
Google Colab** (see below).

```bash
conda activate py311
pip install -r requirements.txt
```

## Pipeline

1. **Prepare data locally**

   ```bash
   python -m src.clean       # raw .dat -> cleaned 1/64 slice (parquet)
   python -m src.features    # 24h time split + train-only encoders
   ```

2. **Train on Google Colab** — open `notebooks/colab_training.ipynb` with a GPU
   runtime. Upload `src/`, `requirements.txt`, `data/processed/` and the prep
   artifacts, then run Blocks D → E → F. Artifacts are written to Google Drive
   and downloaded back into `artifacts/`.

3. **Run the demo locally**

   ```bash
   streamlit run app.py
   ```

## Results

Filled from `artifacts/metrics.json` after Block F (test split, single
evaluation run):

| Model | Recall@10 | MRR@10 | ms/session |
| --- | --- | --- | --- |
| Popularity | — | — | — |
| Rules | — | — | — |
| PrefixSpan | — | — | — |
| Session-KNN | — | — | — |
| GRU4Rec | — | — | — |
| Hybrid | — | — | — |

## License

TBD
