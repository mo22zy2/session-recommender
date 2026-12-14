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
│   ├── data_pipeline.py   # cleaning + preparation + SR-SAN splits
│   ├── eda.py             # exploration figures (before/after preparation)
│   ├── recommenders.py    # popularity / Markov / PrefixSpan
│   └── evaluate.py        # shared top-k evaluation of all methods
├── notebooks/
│   └── colab_sr_san.ipynb  # SR-SAN training on a free Colab GPU
├── scripts/
│   └── download_data.sh   # fetch the raw dataset from Zenodo
├── reports/               # results tables and figures (committed)
├── app.py                 # Streamlit interface
├── main.py model.py utils.py datasets/preprocess.py  # SR-SAN reference code
├── docs/SR-SAN.md         # original SR-SAN implementation notes
├── .gitignore
├── README.md
└── requirements.txt
```

## Roadmap

- [x] Data preprocessing: filter short sessions, split train/test by time
- [x] Baselines: popularity, item co-occurrence (Markov), PrefixSpan mining
- [x] Neural model: SR-SAN (trained on Colab)
- [x] Evaluation: Recall@K, MRR@K, NDCG@K
- [ ] Serving API for real-time recommendations (Streamlit app provided instead)

## How to run

```bash
# 0. environment (Python 3.11)
pip install -r requirements.txt

# 1. get the data (~1.4 GB, kept out of git)
bash scripts/download_data.sh

# 2. clean + prepare + build the SR-SAN splits
python src/data_pipeline.py

# 3. before/after exploration figures -> reports/figures/
python src/eda.py

# 4. CPU baselines + comparison table -> reports/results.csv
python src/evaluate.py

# 5. SR-SAN (needs torch/GPU): open notebooks/colab_sr_san.ipynb on Colab,
#    upload data/processed/{train_1_64.txt,test.txt,sessions_test.pkl},
#    train, download dl_predictions.pkl into data/processed/ and rerun step 4

# 6. interface
streamlit run app.py
```

## Requirements

```bash
pip install -r requirements.txt
```

## License

TBD
