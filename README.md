# Session-Based Next-Item Recommendation Application

Predict the next YooChoose click from an ordered session. Explore the data,
compare models and inspect the reasons behind top-10 recommendations in
Streamlit or Flask.

## Results

The saved run uses 1,405 test prefixes and the same training catalog for every
model.

| Model | Recall@10 | MRR@10 |
|---|---:|---:|
| Popularity | 0.0327 | 0.0171 |
| Rules | 0.2740 | 0.1560 |
| PrefixSpan | 0.1246 | 0.0743 |
| Session-KNN | 0.3943 | 0.1968 |
| GRU4Rec | 0.3843 | 0.2000 |
| SR-SAN | 0.3829 | 0.1943 |
| Hybrid | **0.4121** | **0.2102** |
| Transformers4Rec | 0.3189 | 0.1502 |

See [metrics](artifacts/metrics.json), [evaluation protocol](artifacts/evaluation_protocol.json)
and [validation blend scores](artifacts/hybrid_alpha.json).

## Run locally

Use Conda with Python 3.11 from the project root.

```bash
conda create -n py311 python=3.11
conda activate py311
pip install -r requirements.txt
streamlit run app.py
# Alternatively
python flask_app.py
```

Prepared data and existing checkpoints are included. To rebuild the local
models and evaluation:

```bash
python src/models_mining.py
python src/model_sknn.py
python src/trans4_features.py
python src/run_all_eval.py
```

## Transformers4Rec

The optional NVIDIA [Transformers4Rec](https://github.com/NVIDIA-Merlin/Transformers4Rec)
model uses a causal XLNet with item, category, elapsed-time, hour and weekday
features. Its legacy dependencies are isolated in
`requirements-trans4rec.txt`.

1. Run `python src/trans4_features.py` after preparing data.
2. Open `notebooks/train_trans4rec.ipynb` in Colab and enable GPU.
   Run all cells. At the upload prompt select
   `data/for_colab/train_trans4.parquet`,
   `data/for_colab/val_trans4.parquet` and
   `artifacts/trans4_schema.json` from your computer.
   The notebook includes its own training code and dependency installation.
   Download `trans4rec.pt` into local `artifacts/`.
4. Install the optional dependencies in the environment used for inference
   with `pip install -r requirements-trans4rec.txt`. For CPU-only machines,
   install the matching PyTorch CPU build first using the
   [PyTorch installer](https://pytorch.org/get-started/locally/).
5. Run `python src/run_all_eval.py` and restart the dashboard.

The notebook uses an isolated Python 3.11 environment. Training happens in
Colab. Local inference loads the saved model on CPU. Without the checkpoint or
optional package, the dashboard marks it unavailable.

## Evaluation and data

- All models share the same sampled prefixes, train-ID catalog, exclusion of
  previously clicked items and ascending-ID tie break. Unknown and repeated
  targets count as misses. Test sampling is capped at 20,000 with seed 42.
- Hybrid blends normalized GRU and KNN scores. Its weight is selected on at
  most 2,000 validation prefixes. Test data never selects the weight.
- Interactive Transformer recommendations infer category from the training
  item and use zero for unavailable time features. Evaluation uses observed
  click features.
- Explanations show stored transitions, matching patterns or weighted cosine
  contributions where available. Neural explanations describe the inputs.
  Product artwork is illustrative.

To rebuild preparation, download the
[YooChoose dataset](https://zenodo.org/records/7412233) into
`data/raw/yoochoose-clicks.dat` and run
`notebooks/01_clean_eda_features.ipynb`. Raw data is excluded from Git.
