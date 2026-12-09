# DermaCheck — 2. Model

Part 2 of 3 of the thesis *Building a Cross-Platform Application for Dermatological Disease Diagnosis
Using Machine Learning and Deep Learning on Images* (Lê Đình Tú, FPT University, 2026; supervisor
Dr. Hồ Hải Văn): **1 Data** · **2 Model** (this package) · **3 Application**.

Repositories: [DermaCheck-Data](https://github.com/tuld1911/DermaCheck-Data) · [DermaCheck-Model](https://github.com/tuld1911/DermaCheck-Model) · [DermaCheck-Application](https://github.com/tuld1911/DermaCheck-Application)

It contains the code that trains, compares, evaluates and analyses the models, with the logs and results
of every run. Four backbones (EfficientNet-B0, ResNet-50, ConvNeXt-Tiny, EfficientNetV2-S) are fine-tuned
on Fitzpatrick17k-C with the same recipe and two sampling strategies; the selected model, ConvNeXt-Tiny
(accuracy 0.837, macro-F1 0.746), is checked on DDI and PAD-UFES-20 and across skin types.

## Content

```
src/skinclf/            training library: data, model, losses, engine (progressive fine-tuning), metrics, TTA, experiments
scripts/                training, evaluation, additional experiments, latency benchmark, MLflow logging
configs/                one YAML file per training run
runs/<run>/             config_snapshot.json, run_meta.json, train_log.csv, test_report.json (soups: soup.json)
reports/results_fitz3/  main results (4 models × 2 sampling strategies, skin types, fairness, DDI / PAD-UFES-20)
reports/results_imb/    class-imbalance methods          reports/results_exp/   generalisation experiments
reports/results_hparam/, reports/hparam_search.*        hyperparameter search
reports/training_runs.md                                 summary of every run
reports/thesis/         thesis chapters (Markdown), figures, make_figures.py, build/build_thesis.js
```

## Thesis ↔ code

| Thesis | Code |
|---|---|
| §2.8, §3.4.2 Model and training recipe (progressive fine-tuning, focal loss, class-balanced sampling, mixup/CutMix, TTA) | `src/skinclf/`, `scripts/train.py`, `configs/fitz3_*.yaml`, `configs/fitz3n_*.yaml` |
| §3.4.3, §4.1–4.2.4 Training and comparison of 4 models × 2 sampling strategies | `scripts/run_fitz3.sh`, `scripts/run_fitz3n.sh`, `runs/fitz3_*`, `runs/fitz3n_*` |
| §2.8.7, §4.2.5–4.2.6 Metrics, skin types, fairness (PQD, DPM, EOM, NAR), DDI, PAD-UFES-20 | `src/skinclf/metrics.py` (accuracy, macro-F1), `scripts/evaluate_external.py` (AUROC, skin types, fairness metrics, external sets) → `reports/results_fitz3/` |
| §4.2.8, Appendix A.1 Class-imbalance methods | `configs/fitz3i_*`, `scripts/run_imbalance.sh`, `imbalance_posthoc.py`, `predict_split.py`, `report_imbalance.py` → `reports/results_imb/` |
| §4.2.8, Appendix A.2 Generalisation: fine-grained labels, colour augmentation, Shades of Gray, FairDisCo-style, SWA, model soups, WiSE-FT, ensembles, Swin-T, resolution 384, foundation models | `configs/fitz3x_*`, `configs/fitz3p_*`, `src/skinclf/experiments.py`, `scripts/run_experiments.sh`, `run_soup_sog.sh`, `run_combo.sh`, `run_wise_members.sh`, `run_foundation.sh`, `model_soup.py`, `wise_ft.py`, `ensemble_preds.py`, `foundation_features.py`, `linear_probe.py`, `compare_experiments.py` → `reports/results_exp/` |
| Appendix A.2 Hyperparameter search | `configs/fitz3h_*`, `scripts/run_hparam_sweep.sh`, `scripts/select_hparams.py` |
| §3.8 Experiment tracking (MLflow) | `scripts/log_runs_mlflow.py`, `scripts/mlflow_server.sh` |
| §4.3.4 Model inference time (Table 27) | `scripts/benchmark_latency.py` |
| Figures and thesis document | `reports/thesis/make_figures.py`, `reports/thesis/build/build_thesis.js` |

Run names: `fitz3_<model>` class-balanced sampling, selected by validation macro-F1 (main results);
`fitz3n_<model>` natural sampling, selected by validation accuracy; `fitz3i_*` class imbalance; `fitz3x_*`,
`fitz3p_*`, `soup*` generalisation; `fitz3h_*` hyperparameter search; `_s42` / `_s43` random seed.

## Usage

Python 3.11, PyTorch 2.x, timm 1.0 (tested with torch 2.13, timm 1.0.28); training on an NVIDIA RTX 4060 (8 GB).

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130   # or the build for your platform
pip install -r requirements.txt
python scripts/smoke_test.py                  # checks the pipeline on random data (CPU, no dataset needed)
```

Copy `data/` from part 1 (after preparing the images) into this folder, then:

```bash
python scripts/train.py --config configs/fitz3_convnext_tiny.yaml          # one model (~15 min on RTX 4060)
bash scripts/run_fitz3.sh && bash scripts/run_fitz3n.sh                    # 4 models × 2 sampling + evaluation
python scripts/evaluate_external.py --runs runs/fitz3_convnext_tiny \
    --indomain data/splits_fitz3/test.csv --external data/external/ddi.csv data/external/pad.csv \
    --out reports/results_fitz3
python scripts/benchmark_latency.py --runs runs/fitz3_convnext_tiny --out reports/results_fitz3/latency.json
python scripts/summarize_runs.py                                           # → reports/training_runs.md
```

Each run writes `runs/<run>/best.pt` with its log and test report. The `run_*.sh` scripts run in the
background on the training machine; set `PY=<python of the venv>` if `python` is not the right interpreter.

Thesis figures and document:

```bash
python reports/thesis/make_figures.py diagrams             # "results" redraws result figures, "data" needs the images
cd reports/thesis/build && npm install && node build_thesis.js   # Markdown chapters → Thesis_DermaCheck.docx
```

## Notes

- **Weights.** Only the production checkpoint is distributed, in part 3 (`runs/fitz3_convnext_tiny/best.pt`);
  the other runs can be retrained from their configurations.
- **DDI.** Per-image DDI predictions (`preds/*__ddi.csv`) are not included because the DDI licence does not
  allow redistribution; `evaluate_external.py` recreates them. Aggregate DDI results are in the JSON / Markdown
  files. DDI and PAD-UFES-20 are used only for testing, never for training or model selection.
- Not included: MLflow data (`mlops/`, recreated by `log_runs_mlflow.py`) and foundation-model features
  (`features/`, recreated by `foundation_features.py`). Code comments are in Vietnamese.
