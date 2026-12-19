# Session Recommender — Final Implementation Plan (single source of truth)

> Consolidated from `project_srs.md` + `TODO.md` + `AGENTS.md` + review fixes.
> **This file is the single source of truth.** Where anything conflicts, this wins.
> Requirements source: `project_srs.md` (locked decisions). `README.md` roadmap yields to this plan.

## 1. Goal

Session-based **next-item** recommender on YooChoose: input a click sequence `[i1..ik]`,
output Top-10 next items. Compare Mining (Popularity / Rules / PrefixSpan) vs ML (Session-KNN)
vs DL (GRU4Rec) vs Hybrid — all through **one evaluation harness**. Demo: Streamlit app (3 tabs)
that only loads pre-trained artifacts.

## 2. Locked Decisions (do not revisit)

| Decision | Choice |
|---|---|
| Dataset | YooChoose clicks; buys file only for one optional plot |
| Data size | Most recent **1/64** of sessions |
| Split | **Time-based 24h windows** anchored at `T` = last session-end in slice: test `(T−24h, T]`, val `(T−48h, T−24h]`, train earlier (see Fix 1) |
| Mining | Popularity + transition rules (confidence/lift) + PrefixSpan (maxlen 3, high min_support) |
| ML | Session-KNN (item co-occurrence, cosine, decay 0.8, last 5 items) |
| DL | GRU4Rec in PyTorch (per-position training, see Fix 4) |
| Hybrid | Per-session min-max blend, α tuned on val |
| Metrics | Recall@10, MRR@10, ms/session |
| UI | Streamlit, 3 tabs, artifact-only loading |
| **Training** | **Google Colab GPU — every training step, never locally** (user decision 2026-12-19) |
| **Local env** | **`conda activate py311`** (never system Python 3.14) |

**Cut (do not build):** SASRec, Transformers4Rec, Flask/API, ablations, hyperparameter search, NDCG.

## 3. 🧠 Memory — training on Google Colab, every step

*Do not override; do not train locally. Local RTX 3050 is not used for training, even smoke tests.*

- **On Colab:** fitting Popularity/Rules/PrefixSpan/SKNN + val evals (D), GRU4Rec training incl.
  smoke epoch (E), α grid-search + final test eval (F).
- **Locally:** code, Block A/B prep, toy unit test, Streamlit app.
- **Colab flow:** GPU runtime → log `!nvidia-smi` + `torch.cuda.is_available()` (never assume GPU
  type) → mount Drive → get code+inputs via **zip upload** (src, requirements, `data/processed/`,
  prep artifacts; don't rely on git-clone auth) → train → save artifacts to Drive after every
  improving epoch → **download artifacts to local `artifacts/` before closing the session**.
  On disconnect: remount, resume from Drive checkpoint, note it in the log.
- Colab has torch preinstalled: assert ≥2.2, install only pandas/pyarrow/scikit-learn/scipy/
  prefixspan/matplotlib/streamlit.

## 4. Data Facts (verified)

- `data/raw/yoochoose-clicks.dat`: 33,003,944 clicks, 9,249,729 sessions, 52,739 items,
  2014-04-01 → 2014-09-30; `yoochoose-buys.dat`: ~1.15M rows. Both present locally.
- Last calendar day (2014-09-30) has only ~635 session ends (partial day) → calendar-day split
  rejected (Fix 1).
- Category: **339 distinct values** (0 = 16.3M, S = 10.8M, 1 = 1.7M, … long tail). NOT constant —
  keep SRS frequency encoding. Head of file is misleading (session-id ordered, first rows all 0).
- `main.ipynb` prototype: 12.2% consecutive repeats removed; cleaned ≈ 26.4M clicks /
  6.75M sessions / 34,420 items (pre-slice). **Port this code, don't rewrite.**
- Expected 1/64 slice ≈ 105k sessions, spanning ~2.5 days; expected split sizes: train ≈ 50–60k,
  val ≈ 23k, test ≈ 21–24k sessions.
- Local: 16 cores, 22 GB RAM, RTX 3050 6 GB (unused for training). Git remote:
  `github.com/mo22zy2/session-recommender`.

## 5. Review Fixes (baked into the blocks below)

1. **Split windows, not calendar days** — partial last day would give ~635 test sessions.
   Use 24h windows anchored at last session-end `T`. Gate: stop if test < 5,000 sessions.
2. **No global rare-item filter** — the ≥5-clicks rule runs on **train only** (Block B) to build
   the vocabulary; Block A does per-session cleaning only.
3. **UNK policy** — candidates are ids `1..N` only (never padding/UNK); eval prefixes with UNK
   targets are excluded from Recall/MRR and reported as `target_unk_rate`; GRU keeps UNK tokens
   in sequences; Popularity/Rules/PrefixSpan/SKNN strip UNK from histories before scoring.
4. **GRU scheme** — forward whole padded sequence, `Linear` at every timestep, CrossEntropy at
   each position predicting next item (mask padding). Inference: logits at last position;
   eval scores all prefix positions in one forward pass per session.
5. **Test touched once** — only in Block F after α and all choices are frozen on val.
6. **Feature scope** — Time_Diff/Hour/Weekday/Category are EDA/prep features for plots and the
   SRS "scaling & encoding" checklist; models consume item sequences + train popularity only.

## 6. Project Structure

```
session-recommender/
├── app.py                     # Block G
├── PLAN.md                    # this file — single source of truth
├── AGENTS.md                  # memory pointer (keep; points here)
├── notebooks/
│   ├── colab_training.ipynb   # ALL training runs (Blocks D–F)
│   └── main.ipynb             # EDA record (already moved from root)
├── data/raw/                  # .dat files (git-ignored)
├── data/processed/            # parquets + session pickles (git-ignored)
├── src/
│   ├── __init__.py
│   ├── clean.py               # Block A
│   ├── features.py            # Block B
│   ├── evaluate.py            # Block C
│   └── models/
│       ├── __init__.py
│       ├── popularity.py  rules.py  prefixspan_model.py  sknn.py
│       ├── gru4rec.py         # Block E
│       └── hybrid.py          # Block F
├── artifacts/                 # metrics.json, stats JSONs, encoders.json, popularity.npy,
│   │                          # sessions_*.pkl, rules.json, prefixspan_patterns.json,
│   │                          # sknn_similarity.npz, gru4rec.pt
└── outputs/plots/             # every plot saved as PNG
```

**Conventions (all blocks):** seed 42 everywhere; each script runnable standalone
(`python -m src.clean`, …); encoded ids `0`=padding, `1..N`=train items, `N+1`=UNK; every model
exposes `score_all(session) -> np.ndarray` (length N+2, higher = better) + `predict(session, 10)`;
artifacts saved as plain data (dicts/JSON/npz/`state_dict`), never pickled custom objects
(Colab↔local version safety); `.gitignore`: ignore `data/`, `artifacts/*.pt|*.pkl|*.npz`,
`outputs/`; commit `metrics.json`, stats JSONs, plots, report.

## 7. Build Order

```
Phase 0 (conda py311 + Colab setup) → A Clean → B Split+Features → C Eval harness
                                                          │
        D Mining+ML ◄─────────────────────────────────────┘      ┐
        E GRU4Rec → F Hybrid → G Streamlit app → H Delivery       │ D+E+F on Colab
                                                                  ┘
```

---

## Phase 0 — Setup

- [ ] `conda activate py311` (local env for prep + app; verify `python --version` is 3.11/3.12)
- [ ] `pip install -r requirements.txt` — **remove `lightgbm`**, **add `scipy`** (used by SKNN)
- [ ] Verify: `python -c "import pandas, sklearn, pyarrow, scipy, streamlit; print('ok')"`
- [ ] Create folders: `src/models/`, `data/processed/`, `artifacts/`, `outputs/plots/`
      (+ `__init__.py` in `src/` and `src/models/`)
- [ ] Confirm raw files exist
- [ ] Create `notebooks/colab_training.ipynb`: GPU runtime, `!nvidia-smi` + CUDA check logged,
      Drive mount, zip-upload workflow documented (one cell per step, kept in repo as run record)
- **Gate:** local imports OK; Colab shows CUDA `True` with GPU name logged.

---

## Block A — Clean + Raw EDA (local) → `src/clean.py`

*Port `main.ipynb` cells 0–2. Per-session cleaning only — the ≥5-clicks item filter moves to B.*

- [ ] `load_raw`: `header=None`, names `session_id,timestamp,item_id,category`,
      `session_id/item_id=int64`, `parse_dates=["timestamp"]`; sort by `(session_id, timestamp)`
- [ ] **Before stats** → `artifacts/stats_before.json`: rows, sessions, items, date range, nulls
      per column, exact-duplicate count, session-length describe, % length-1, item-freq stats,
      `category_nunique` (expect ≈339)
- [ ] Plots (saved PNG, dpi ≥150, app reads files):
      `outputs/plots/raw_overview.png` (2×2: session-length hist log-y capped 30, Top-20 items,
      popularity log-log, clicks/day) + `raw_missing_dups.png`
- [ ] Cleaning in SRS order: drop null `session_id/timestamp/item_id` → fill null category
      `"Unknown"` → drop exact duplicates `(session_id,timestamp,item_id)` → sort →
      drop **consecutive** repeats only (same session+item as previous row) →
      drop sessions with length < 2. **No item-frequency filter here.**
- [ ] Log counts removed per step (ballpark: 12.2% consecutive repeats)
- [ ] **1/64 slice**: per-session last timestamp, sort desc, keep `ceil(n/64)` (~105k sessions);
      log cutoff + counts in stats
- [ ] Save `data/processed/cleaned.parquet` (no index)
- [ ] **After stats** → `stats_after_clean.json` (same fields) + `cleaned_overview.png`
- [ ] Optional buys plot → `outputs/plots/buys_overview.png` (first to drop if behind)
- **Gate:** `python -m src.clean` end-to-end; no nulls, no consecutive dups, all sessions ≥2,
  slice row count ≈ cleaned/64 (±5%); stats JSONs + PNGs on disk; category count logged.

---

## Block B — Split + Features + Encoders (local) → `src/features.py`

> ⚠️ Split FIRST; fit every statistic on **train only** (leakage invalidates results).

- [ ] **24h-window split** by session-end time, `T` = max in slice: test `(T−24h,T]`,
      val `(T−48h,T−24h]`, train rest. Log counts + date ranges. **Stop and report if test
      < 5,000 sessions.** Save `data/processed/{train,val,test}.parquet`
- [ ] **Train-only vocabulary**: items with ≥5 train clicks → ids `1..N` (frequency desc);
      all other train items + all unseen val/test items → UNK `N+1`
- [ ] Features for EDA/report (not model inputs): `Time_Diff` (first=0), `Hour_of_Day`,
      `Day_of_Week`, `Session_Length`, `Item_Popularity` (train counts), Category frequency
      encoding; `log1p`+`StandardScaler` (fit train only) for Time_Diff/Popularity/Session_Length
- [ ] Artifacts: `encoders.json` (maps, unk_idx, vocab_size, scaler params, config),
      `popularity.npy`, `sessions_{train,val,test}.pkl` (encoded lists, UNK kept),
      `stats_after_prep.json` (per-split rows/sessions/items, UNK rate, `target_unk_rate`,
      date ranges)
- [ ] Plots: `time_diff_log1p.png`, `hour_weekday_heatmap.png`, optional
      `transition_top30.png`, optional category distribution
- **Gate:** split counts sane (test ≥5k); no window overlap; ids ∈ [0, N+1]; decode round-trip OK.

---

## Block C — Evaluation Harness (local) → `src/evaluate.py`

*Build before any model. All of D–F judged only through this file.*

- [ ] `expand_prefixes(session)` → `(prefix, target)` pairs
- [ ] `top10_from_scores(scores, seen)`: seen → −inf, argpartition top-10, deterministic
      tie-break (higher score, then lower idx); candidates `1..N` only
- [ ] Prefixes with **UNK target excluded** from Recall/MRR denominators; count them
- [ ] `evaluate(model, sessions)`: Recall@10, MRR@10, `ms_per_session` **and** `ms_per_prefix`
      (CUDA-synced timing on Colab; warm-up excluded), breakdown 1–2 / 3–5 / 6+
- [ ] Model interface: `score_all(session)`; optional batch scorer for GRU (all prefix positions
      in one forward pass)
- [ ] Toy test locally: `[10,20,30]` with fake scorer → recall=1, rank=1, mrr=1
- **Gate:** toy test passes; sane dict from a popularity stub.

---

## Block D — Mining + ML (Google Colab: fit + val-eval) → `src/models/`

*Write/debug code locally; fit/evaluate on Colab. Inputs: split parquets + `encoders.pkl`/sessions;
outputs downloaded to local `artifacts/`.*

- [ ] **Popularity** (`popularity.py`): train frequency vector; Top-10 sanity check
- [ ] **Rules** (`rules.py`): consecutive pair counts; confidence = count(A→B)/count(A→·);
      lift = conf/P(B); min support 5; score by confidence of last known item, fallback
      second-to-last → popularity; save `rules.json`
- [ ] **PrefixSpan** (`prefixspan_model.py`): toy-verify `min_support` semantics on Colab first
      (fraction vs count — don't assume); sample ≤20k train sessions (seed 42), maxlen 3,
      5-min budget, shrink sample/length before anything else; score = summed support of
      patterns ending with last 1–2 items, fallback popularity; save `prefixspan_patterns.json`
- [ ] **Session-KNN** (`sknn.py`): within-session co-occurrence (cap 50 clicks/session),
      cosine CSR, top-100 neighbors/item; score = decayed sum over last 5 known items
      (last=1.0, ×0.8 per step); save `sknn_similarity.npz` + pop array
- **Gate:** val metrics for all 4 in a run log; artifacts downloaded and reloadable locally.

---

## Block E — GRU4Rec (Google Colab) → `src/models/gru4rec.py`

- [ ] Smoke test on Colab first: 200 examples, 1 epoch, loss decreases, checkpoint loads
- [ ] Data: encoded train sessions, UNK kept; pad batches with 0, batch 512, shuffle, seed 42
- [ ] Model: `Embedding(N+2,128,padding_idx=0)` → `GRU(128,batch_first=True)` →
      `Linear(128,N+2)` at **every timestep**; CE at each position predicting next item
      (mask padding); Adam 1e-3
- [ ] Assert `torch.cuda.is_available()` (fail loudly, no CPU fallback); log GPU name
- [ ] 3–5 epochs; val eval each epoch; early stop on val Recall@10 (patience 2); save best to
      Drive `artifacts/gru4rec.pt` = `{state_dict, config, vocab_size, best_val_recall}` after
      every improvement; per-epoch log to Drive + notebook output
- [ ] Download `gru4rec.pt` to local `artifacts/`; **val metrics only — no test**
- **Gate:** checkpoint loads locally; val metrics recorded; run log (GPU, epochs, best val) in repo.

---

## Block F — Hybrid + Final Results (Google Colab) → `src/models/hybrid.py`

- [ ] Per-session min-max normalize full score vectors (union of candidates + popularity top-100)
- [ ] Short-session rule (prefix ≤2 or last item rare <5 train clicks): equal-weight
      Rules+PrefixSpan+SKNN blend (popularity only if all zero)
- [ ] Normal rule: `α·GRU + (1−α)·SKNN`
- [ ] α grid 0.0–1.0 step 0.1 on **val only** (tie → higher MRR); log full α curve; freeze α
- [ ] **Single test evaluation** of all models + hybrid
- [ ] `artifacts/metrics.json` (downloaded to local): split sizes, vocab, α, α curve,
      `training_environment: "google-colab"`, `colab_gpu`, per-model recall@10/mrr@10/
      ms_per_session/ms_per_prefix/by_length — feeds app Tab 3 and README table
- [ ] Optional `src/run_pipeline.py` (skip if behind)
- **Gate:** metrics.json exists; README table generated from it, never hand-typed.

---

## Block G — Streamlit App (local) → `app.py`

> App only loads artifacts — no training, fitting, or mining. Missing artifacts → clear error
> pointing to `notebooks/colab_training.ipynb`.

- [ ] Cached loads: `@st.cache_resource` (models/matrices), `@st.cache_data` (stats/metrics/plots)
- [ ] **Tab 1 Data:** Raw/Prepared toggle → stats JSON tables + saved PNGs
- [ ] **Tab 2 Recommend:** multiselect 2–5 items from Top-500 train items (display original ids;
      **order = click order**, never sort); Top-10 columns: Mining / SKNN / GRU4Rec / Hybrid
      (hybrid = Block F logic); show item ids + which model(s) suggested each
- [ ] **Tab 3 Results:** metrics table + grouped bar chart from `metrics.json`
- [ ] Edge cases visible: UNK/unknown item, length-1 session, <10 candidates (pad from
      popularity, note in UI)
- **Gate:** app runs with `data/processed/` renamed away (proves artifact-only).

---

## Block H — Delivery (local)

- [ ] Rewrite `README.md`: dataset section (Linux commands too — data already present),
      shipped pipeline, run order (conda py311 prep → **Colab training** → download artifacts →
      `streamlit run app.py`), Colab rule stated, remove SASRec/API/NDCG promises
- [ ] Results table pasted **from `metrics.json`**
- [ ] `report.md`: problem → pipeline → before/after plots → results → per-model analysis by
      length bucket → limitations (24h-window reason, train-only vocab, UNK exclusion,
      unused features, actual Colab GPU, PrefixSpan sample)
- [x] Housekeeping (done at scaffold time): `main.ipynb` → `notebooks/`, `mock.ipynb` deleted,
      `PLAN.md` is the single source of truth, `AGENTS.md` points here, `.gitignore` updated
- [ ] Final `.gitignore` / artifact check before the demo
- [ ] Clean-room rehearsal: new terminal → `conda activate py311` → `streamlit run app.py` →
      3-item demo

### ✅ Final Acceptance Checklist
- [ ] Cleaning from raw: nulls + duplicates, before/after stats & plots
- [ ] Train-only scaling/encoding; 24h-window split, no overlap
- [ ] Visuals before AND after prep in `outputs/plots/`
- [ ] Mining + ML + DL + Hybrid comparable via one harness
- [ ] Recall@10 / MRR@10 / ms-session table from `metrics.json`
- [ ] Streamlit 3 tabs, artifact-only
- [ ] Seeds fixed at 42; all training ran on Colab; artifacts reproducible

## 8. Risks & Drop Order

| Risk | Mitigation |
|---|---|
| Leakage | Split first (B); train-only vocab/stats; α on val only; test once (F) |
| Partial-day test set | 24h windows at `T`; abort if test <5k (B) |
| PrefixSpan slow/API mismatch | Toy-verify API first; sample/length/support cuts; 5-min budget |
| GRU memory | Check assigned Colab GPU; top-K vocab cap if needed; smoke test first |
| Colab disconnect | Drive checkpoints every improvement; download before closing; resume from Drive |
| Python 3.14 system | Always `conda activate py311` |
| Behind schedule | Drop: buys plot → transition plot → PrefixSpan depth → run_pipeline. **Never drop:** eval, GRU, hybrid, app |
