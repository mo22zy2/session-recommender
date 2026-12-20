# Session-Based Next-Item Recommendation Application

Predict the next YooChoose click from an ordered browsing session and compare
seven recommendation methods. Streamlit displays the top ten eligible ItemIDs
and the saved evaluation results.

## Setup

Use Python 3.11 from the project root.

```bash
conda create -n py311 python=3.11
conda activate py311
pip install -r requirements.txt
```

Prepared data and trained checkpoints are included. To explore the application
with the saved artifacts, run `streamlit run app.py`.

## Rebuild the pipeline

1. Download the [YooChoose dataset](https://zenodo.org/records/7412233) and put
   the click file at `data/raw/yoochoose-clicks.dat`. Raw data is excluded from
   Git. The full file requires substantial memory.
2. Run `notebooks/01_clean_eda_features.ipynb` from the project folder. It cleans
   clicks, splits sessions by final timestamp, encodes items and scales elapsed
   time using training data. Four exploration plots are saved in `assets/`.
3. Build the local models.

   ```bash
   python src/models_mining.py
   python src/model_sknn.py
   ```

4. Reuse the included neural checkpoints or train on Colab. Upload
   `data/for_colab/` and `artifacts/n_items.json` with their directory structure.
   Run `notebooks/train_gru4rec.ipynb` and `notebooks/train_srsan.ipynb` on a GPU.
   Download the checkpoints to `artifacts/`. Local scripts only run inference.
5. Evaluate and launch.

   ```bash
   python src/run_all_eval.py
   streamlit run app.py
   ```

The evaluation selects the Hybrid weight on validation data and evaluates all
models on the same test prefixes. Recommendations exclude observed items and
fill short lists from training popularity. The script saves
`artifacts/metrics.json`, `artifacts/hybrid_alpha.json` and
`assets/metrics_comparison.png`.

In Streamlit, open **Recommendations** to search the catalog by demo name or
ItemID, add items in browsing order, and compare the model tabs. Use Remove
Last or Clear Session to change the sequence. SVG illustrations and names are
consistent examples assigned for display; YooChoose has no verified product names.

## Project structure

- `notebooks/` — preparation and Colab training
- `src/` — splitting, plots, model scoring and evaluation
- `data/processed/` — cleaned and prepared clicks
- `data/for_colab/` — encoded session sequences
- `artifacts/` — mappings, checkpoints and metrics
- `assets/` — plots

Time scaling is for educational analysis. The recommendation models primarily
consume item sequences. Existing mappings are reused when rebuilding with
matching training items to keep the checkpoints compatible.

See [PROJECT_REPORT.md](PROJECT_REPORT.md) for the methods and conclusion.
