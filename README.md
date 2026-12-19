# Session-Based Next-Item Recommendation

A YooChoose recommendation application that predicts the next item from an
ordered sequence of clicks. The Streamlit dashboard lets you explore the data,
compare models and inspect their top-10 recommendations.

## Results

Test-set results from the saved evaluation run.

| Model | Recall@10 | MRR@10 |
|---|---:|---:|
| Popularity | 0.0327 | 0.0171 |
| Rules | 0.2683 | 0.1546 |
| PrefixSpan | 0.1203 | 0.0733 |
| Session-KNN | **0.3943** | 0.1968 |
| GRU4Rec | 0.3843 | **0.2000** |
| SR-SAN | 0.3829 | 0.1943 |
| Hybrid | 0.3352 | 0.1777 |

![Model comparison](assets/metrics_comparison.png)

Recall@10 measures how often the next item appears in the first ten results.
MRR@10 rewards placing it near the top. Full metrics and prefix-length
breakdowns are available in [metrics.json](artifacts/metrics.json).

## Approach

- **Preparation** cleans clicks, filters infrequent items and short sessions,
  selects recent sessions and splits by session end time. Encoders and scalers
  are fitted on training data.
- **Mining** compares popularity, transition rules and PrefixSpan.
- **Session-KNN** scores items using cosine similarity from shared sessions.
- **Neural models** use a GRU and a self-attention model trained in Colab.
- **Hybrid** blends model scores, with its weight selected on validation data.

Evaluation excludes items already present in the prefix. Illustrations in the
dashboard are demo artwork because YooChoose does not provide product photos.

## Setup

Python 3.11 is recommended.

```bash
conda create -n py311 python=3.11
conda activate py311
pip install -r requirements.txt
```

Prepared data and trained models are included. To launch the dashboard after
installing dependencies, run `streamlit run app.py` from the project root.
The raw dataset is excluded. To repeat preparation, download the
[YooChoose dataset](https://zenodo.org/records/7412233) and place the headerless
click file at `data/raw/yoochoose-clicks.dat`. The preparation notebook loads
the raw file into memory and requires substantial RAM.

## Run

The included artifacts allow immediate use of the dashboard. To rebuild them:

1. Open `notebooks/01_clean_eda_features.ipynb` with the Python environment
   above and run all cells. It generates the splits, encoded sequences and plots.
2. From the project root, run the local models.

   ```bash
   python src/models_mining.py
   python src/model_sknn.py
   ```

3. In Colab, upload `data/for_colab/` and `artifacts/n_items.json` with their
   directory structure. Run `notebooks/train_gru4rec.ipynb` on a GPU and
   download `artifacts/gru4rec.pt` into the local `artifacts/` directory.
   The optional `notebooks/train_srsan.ipynb` produces `artifacts/srsan.pt`.
4. Evaluate and launch the dashboard.

   ```bash
   python src/run_all_eval.py
   streamlit run app.py
   ```

The evaluation can take several minutes on CPU. The dashboard opens at the
local URL printed by Streamlit.

## Project layout

```text
notebooks/   Preparation, exploration and neural training
src/         Models, evaluation and dashboard logic
assets/      Generated plots
artifacts/   Metrics, summaries and locally generated model files
app.py       Streamlit dashboard
```
