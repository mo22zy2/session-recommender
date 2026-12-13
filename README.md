# Session Recommender

Session-based recommendation system for e-commerce, built on the
[Yoochoose](https://zenodo.org/records/7412233) dataset from the
[RecSys Challenge 2015](https://recsyschallenge.com/2015/).

Given a user's click sequence within a session, the goal is to predict
which item(s) they are most likely to interact with (or buy) next.

## Dataset

Yoochoose contains anonymized click and purchase events from an
e-commerce site, split by session.

### Download

The commands below are for **Windows** (PowerShell or Command Prompt).
`curl.exe` ships with Windows 10+; `-C -` resumes an interrupted download.

```powershell
curl.exe -L -C - "https://zenodo.org/records/7412233/files/yoochoose-buys.dat.zip?download=1" -o yoochoose-buys.dat.zip
curl.exe -L -C - "https://zenodo.org/records/7412233/files/yoochoose-clicks.dat.zip?download=1" -o yoochoose-clicks.dat.zip
```

Extract the archives into `data/raw/`:

```powershell
Expand-Archive -Path yoochoose-buys.dat.zip   -DestinationPath data/raw -Force
Expand-Archive -Path yoochoose-clicks.dat.zip -DestinationPath data/raw -Force
```

### Files

| File | Columns | Rows (full dataset) |
| --- | --- | --- |
| `yoochoose-clicks.dat` | `session_id, timestamp, item_id, item_category` | ~33M |
| `yoochoose-buys.dat` | `session_id, timestamp, item_id, price, quantity` | ~1.15M |

- **clicks** – every item view in a session.
- **buys** – purchase events; a session that contains a buy is a positive session.

> The raw data files are **not** part of this repository. They are large
> (~1 GB+ uncompressed) and are ignored by git (see `.gitignore`).
> Download them locally with the commands above.

## Project structure

```
session-recommender/
├── data/
│   └── raw/            # yoochoose-clicks.dat, yoochoose-buys.dat (not committed)
├── src/                # preprocessing, models, evaluation
├── notebooks/          # experiments and EDA
├── .gitignore
├── README.md
└── requirements.txt
```

## Roadmap

- [ ] Data preprocessing: filter short sessions, split train/test by time
- [ ] Baselines: popularity, item co-occurrence, item-kNN
- [ ] Neural models: GRU4Rec, SASRec
- [ ] Evaluation: Recall@K, MRR@K, NDCG@K
- [ ] Serving API for real-time recommendations

## Requirements

```bash
pip install -r requirements.txt
```

## License

TBD
