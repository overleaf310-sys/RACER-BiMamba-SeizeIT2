
from pathlib import Path
import zipfile, shutil, hashlib
import pypandoc

readme = r"""# RACER-BiMamba: SeizeIT2 Multimodal Seizure-Detection Experiments

This repository contains the experiment drivers and analysis scripts used for the SeizeIT2 six-model comparison, including RACER-BiMamba v1/v2, validation-prediction analysis, window-duration comparisons, and feature-space visualization.

> **Reproducibility status of this source snapshot: PARTIAL.**
>
> The scripts currently included in this package are not, by themselves, a complete executable reproduction. The six-model training driver imports three essential project modules that are not present in this snapshot. The model implementation files and the raw EDF-to-NPZ preprocessing implementation are also not included. The missing components are listed in [Source files that must be restored](#source-files-that-must-be-restored).
>
> Please do not describe this snapshot as a complete reproduction package until those files have been restored and the published experiment has been rerun or independently verified.

---

## 1. Project overview

The project evaluates seizure/non-seizure classification using synchronized physiological signals from the SeizeIT2 dataset. The experimental comparison includes six Mamba-family model configurations:

1. Mamba (adapted)
2. S-Mamba (adapted)
3. EEGMamba-style (EEG only)
4. Reliability-BiMamba
5. RACER-BiMamba v1
6. RACER-BiMamba v2 (proposed)

The training driver produces a seizure probability for each input window. The evaluation scripts calculate window-level metrics and create publication figures. Additional scripts calculate subject-wise metrics, compare 5-, 10-, and 15-second windows, and visualize learned pre-classifier representations using t-SNE.

The first three configurations are adaptations used in this project. They should not be described as exact official reproductions of the original Mamba, S-Mamba, or EEGMamba implementations unless the corresponding original architecture and training details have been independently verified.

## 2. Experimental task and signal configuration

### 2.1 Prediction task

The classification target is binary:

| Label | Meaning |
|---:|---|
| `0` | Non-seizure |
| `1` | Seizure |

The model returns logits during inference. The training/evaluation driver applies a sigmoid to obtain `prob_seizure`. A default decision threshold of 0.5 is used to generate `y_pred`, unless another threshold is supplied.

### 2.2 Modalities and input dimensions

The six-model driver checks for the following channel configuration:

| Modality | Number of channels |
|---|---:|
| EEG | 2 |
| ECG | 1 |
| EMG | 1 |

The SeizeIT2 experiment configuration associated with this project uses a sampling frequency of 256 Hz and 5-second windows. A 5-second window therefore contains 1,280 samples per channel.

The preprocessing configuration recorded for the experiment is:

| Modality | Band-pass range | Filter |
|---|---:|---|
| EEG | 0.5–40 Hz | Fourth-order, zero-phase |
| ECG | 0.5–40 Hz | Fourth-order, zero-phase |
| EMG | 10–100 Hz | Fourth-order, zero-phase |

**Important:** The raw EDF preprocessing implementation is not included in the current source snapshot. These settings document the experiment configuration; they are not evidence that the current repository can regenerate the processed NPZ files from raw EDF recordings. Restore the exact preprocessing script and its configuration before claiming end-to-end reproducibility.

### 2.3 Window-duration experiments

The evaluation package includes a script for comparing 5-, 10-, and 15-second experiments. It reads three independently generated result directories; it does not create the three datasets or train the models. Each result directory must contain predictions from the corresponding window-duration experiment.

## 3. Model configurations

The model identifiers used by the scripts are fixed as follows:

| Code identifier | Display name | Input scope |
|---|---|---|
| `Mamba_adapted` | Mamba (adapted) | Adapted baseline |
| `S_Mamba_adapted` | S-Mamba (adapted) | Adapted baseline |
| `EEGMamba_style_EEG_only` | EEGMamba-style (EEG only) | EEG-only baseline |
| `Reliability_BiMamba` | Reliability-BiMamba | Reliability-aware multimodal model |
| `RACER_BiMamba_v1` | RACER-BiMamba v1 | Earlier RACER model |
| `RACER_BiMamba_v2` | RACER-BiMamba v2 | Proposed updated RACER model |

The exact layer-by-layer definitions are in the model source modules, which must be restored to this repository. Do not infer architectural details from the model names alone.

## 4. Repository structure

### 4.1 Files included in the current source snapshot

```text
RACER_BiMamba/
├── README.md
├── training/
│   ├── run_SeizeIT2_6Mamba_80_20_20_features.py
│   └── run_SeizeIT2_5Mamba_80_20_20_features.py
├── evaluation/
│   ├── plot_SeizeIT2_6Mamba_CM_ROC_Loss.py
│   ├── plot_SeizeIT2_six_models_ROC_single.py
│   ├── plot_SeizeIT2_subjectwise_six_Mamba_integrated.py
│   ├── plot_SeizeIT2_window_level_5s_10s_15s.py
│   └── plot_RACER_BiMamba_v1_subjectwise_fixed.py
└── visualization/
    ├── capture_SeizeIT2_fusion_features.py
    ├── plot_SeizeIT2_six_model_fusion_tsne.py
    └── plot_SeizeIT2_six_model_tSNE_publication_clean.py
```

### 4.2 Required full-repository structure

The following is the recommended structure for the complete release. Items marked **restore** are not included in the current snapshot.

```text
RACER_BiMamba/
├── README.md
├── requirements.txt
├── models/                              # restore
│   ├── Mamba.py
│   ├── S_Mamba.py
│   ├── EEGMamba.py
│   ├── Reliability_BiMamba.py
│   ├── RACER_BiMamba_v1.py
│   └── RACER_BiMamba_v2.py
├── preprocessing/                       # restore exact implementation
│   ├── ...
├── training/
│   ├── run_SeizeIT2_6Mamba_80_20_20_features.py
│   ├── run_SeizeIT2_5Mamba_80_20_20_features.py
│   ├── run_SeizeIT2_5Mamba_LOSO.py      # required import; restore
│   ├── train_Reliability_MBiM_SeqNet_v2.py # required import; restore
│   └── train_RACER_BiMamba_v2.py        # required import; restore
├── evaluation/
│   ├── plot_SeizeIT2_6Mamba_CM_ROC_Loss.py
│   ├── plot_SeizeIT2_six_models_ROC_single.py
│   ├── plot_SeizeIT2_subjectwise_six_Mamba_integrated.py
│   ├── plot_SeizeIT2_window_level_5s_10s_15s.py
│   └── plot_RACER_BiMamba_v1_subjectwise_fixed.py
├── visualization/
│   ├── capture_SeizeIT2_fusion_features.py
│   ├── plot_SeizeIT2_six_model_fusion_tsne.py
│   └── plot_SeizeIT2_six_model_tSNE_publication_clean.py
├── scripts/                             # optional convenience launchers
└── data/                                # do not commit restricted/raw data
```

The training driver imports `run_SeizeIT2_5Mamba_LOSO`, `train_Reliability_MBiM_SeqNet_v2`, and `train_RACER_BiMamba_v2` directly as Python modules. Restore these modules at the repository root or in a directory included in `PYTHONPATH`, and preserve their expected import names.

## 5. Data access and expected input files

### 5.1 Data are not included

This repository does not contain the SeizeIT2 recordings, patient-identifiable information, or processed NPZ data. Obtain the dataset through its authorized distribution route and follow its data-use terms. Do not upload raw clinical recordings, identifiable metadata, credentials, or restricted data to a public code repository.

### 5.2 Manifest layout expected by the six-model runner

The six-model training script reads the original manifests from a `fold_1` directory under `--splits_dir`:

```text
/path/to/seizeit2_manifests/
└── fold_1/
    ├── train_manifest.csv
    ├── val_manifest.csv
    └── test_manifest.csv
```

Each manifest must contain these columns:

| Column | Purpose |
|---|---|
| `subject` | Subject identifier |
| `file` | Path to the processed NPZ file for the recording/window collection |
| `n_windows` | Number of windows represented by the file/manifest row |
| `n_seizure_windows` | Number of seizure windows |
| `n_nonseizure_windows` | Number of non-seizure windows |
| `target_fs` | Target sampling frequency |

The script resolves NPZ paths using the path as written, relative to the manifest directory, or relative to the current working directory. It stops if a referenced NPZ file cannot be found.

**NPZ schema limitation:** The exact arrays and keys inside the NPZ files are read by `IndexedDataset` in the missing `train_Reliability_MBiM_SeqNet_v2.py` module. That module is not present in this snapshot. Consequently, this README does not invent an NPZ key schema. Restore the original dataset class before preparing new NPZ files.

### 5.3 Subject-level split checks

The included six-model driver creates a new subject-level 80/20/20 partition by pooling the subjects in the original train, validation, and test manifests. The current code requires exactly 120 unique subjects:

| New partition | Number of subjects |
|---|---:|
| Training | 80 |
| Validation | 20 |
| Test | 20 |
| **Total** | **120** |

The default required training subjects are `113`, `005`, and `094`. The remaining subjects are assigned using the specified split seed unless exact validation/test subject lists are supplied.

The script checks that:

- Original train, validation, and test subject sets do not overlap.
- The pooled manifests contain exactly 120 unique subjects.
- Required training subjects exist in the manifests.
- New validation and test subject lists do not overlap with required training subjects or each other.
- A single NPZ file is not assigned to multiple subjects.
- Both validation and test partitions contain seizure and non-seizure windows.
- The manifest window counts agree with the loaded datasets.

The original manifests are not overwritten. New manifests and a subject assignment audit are written to the output directory.

## 6. Environment and installation

The training driver is written to be compatible with Python 3.8. Use a PyTorch build compatible with the Python version and CUDA runtime on the machine where the experiments will run.

### 6.1 Create an isolated environment

Example using Conda:

```bash
conda create -n racer_bimamba python=3.8 -y
conda activate racer_bimamba
python -m pip install --upgrade pip
```

### 6.2 Install the core packages

```bash
python -m pip install numpy pandas scikit-learn matplotlib
```

Install PyTorch using the official installation selector for the server's operating system, Python version, CUDA runtime, and GPU driver:

- https://pytorch.org/get-started/locally/

Verify the environment:

```bash
python - <<'PY'
import sys
import numpy
import pandas
import sklearn
import matplotlib
import torch

print("Python:", sys.version)
print("NumPy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("Matplotlib:", matplotlib.__version__)
print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
PY
```

The complete dependency list cannot be finalized until the missing model and preprocessing modules are restored and their imports are checked. Do not assume that the packages listed above are the complete dependency set.

After restoring all source files and successfully running the experiment, record the actual environment:

```bash
python -m pip freeze > requirements-lock.txt
```

For a public release, include a tested `requirements.txt` or environment lock file rather than an unverified list of package versions.

## 7. Training

### 7.1 Important distinction: the included runner is an 80/20/20 split driver

`run_SeizeIT2_6Mamba_80_20_20_features.py` creates one new 80/20/20 subject-wise partition from the subjects in the three original manifests. It is **not a 20-fold cross-validation driver**.

If the manuscript reports the 20-fold cross-validation results, the exact 20-fold training/evaluation script and fold assignments must also be added to the repository. Do not cite this single 80/20/20 runner as the implementation of a 20-fold experiment.

### 7.2 Run a split audit before training

After restoring the missing modules and setting up the manifests:

```bash
cd /path/to/RACER_BiMamba

export PYTHONPATH="$PWD:$PWD/training:$PWD/models:$PWD/evaluation:$PWD/visualization"

python -u training/run_SeizeIT2_6Mamba_80_20_20_features.py \
  --splits_dir /path/to/seizeit2_manifests \
  --out_dir /path/to/results_6Mamba_80_20_20 \
  --split_seed 42 \
  --split_only
```

Inspect the following files before starting model training:

```text
results_6Mamba_80_20_20/
├── subject_assignment_120.csv
├── subject_split_audit.json
└── derived_manifests/
    ├── train_manifest.csv
    ├── val_manifest.csv
    └── test_manifest.csv
```

Confirm that the subject identities and partition counts match the protocol approved for the experiment.

### 7.3 Train all six models

The six-model script defaults to three epochs. To request a 20-epoch run, set `--epochs 20` explicitly.

Example:

```bash
python -u training/run_SeizeIT2_6Mamba_80_20_20_features.py \
  --splits_dir /path/to/seizeit2_manifests \
  --out_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --split_seed 42 \
  --epochs 20 \
  --seeds 42 \
  --models \
    Mamba_adapted \
    S_Mamba_adapted \
    EEGMamba_style_EEG_only \
    Reliability_BiMamba \
    RACER_BiMamba_v1 \
    RACER_BiMamba_v2 \
  --batch_size 16 \
  --d_model 128 \
  --n_layers 2 \
  --d_state 16 \
  --expand 2 \
  --dropout 0.3 \
  --ssm_downsample 1 \
  --scan_mode sequential \
  --scan_chunk 16 \
  --lr 1e-3 \
  --lr_rel 1e-3 \
  --lr_racer 3e-4 \
  --lr_v2 2e-4 \
  --weight_decay 1e-4 \
  --threshold 0.5 \
  --save_checkpoints \
  --save_features
```

These are the defaults encoded in the available runner, with the epoch count explicitly set to 20. If the final experiment used different non-default settings, replace these values with the exact values recorded in the original run configuration and console log.

### 7.4 Training and model-selection behavior

The available six-model runner:

- Initializes models from scratch; it explicitly disables the RACER v2 initialization/evaluation checkpoint options.
- Uses AdamW optimization.
- Evaluates the validation set after each training epoch.
- Selects the best checkpoint using validation AUROC; lower Brier score is used as the tie-breaker.
- Saves the best validation predictions for each model and seed.
- Keeps the test partition sealed unless `--evaluate_test` is supplied.
- Saves checkpoints when `--save_checkpoints` or `--save_features` is enabled.
- Exports validation features when `--save_features` is enabled.

**Early stopping:** The included six-model runner executes the requested number of epochs and selects the best validation epoch. It does not implement patience-based early stopping. Do not report early stopping for this runner unless the exact final training implementation is updated to include it.

**Pilot runs:** `--train_batches` is intended only for a quick technical smoke test. Any run with `--train_batches` greater than zero is batch-limited and must not be reported as a full training experiment. The script also marks runs of three epochs or fewer as pilot/non-converged runs.

### 7.5 Test-set evaluation

The test set is sealed by default. Do not use test metrics to select models, epochs, thresholds, or hyperparameters.

Only after the complete protocol and model selection are frozen, a test evaluation can be explicitly enabled by adding:

```bash
--evaluate_test
```

The script labels such a run as test-unsealed. Use a prespecified final evaluation procedure and retain the resulting test predictions and provenance. Do not repeatedly inspect the test set while modifying the model.

### 7.6 Output files from training

A successful run writes files similar to:

```text
results_6Mamba_80_20_20_seed42/
├── run_config.json
├── subject_assignment_120.csv
├── subject_split_audit.json
├── derived_manifests/
│   ├── train_manifest.csv
│   ├── val_manifest.csv
│   └── test_manifest.csv
├── per_epoch_validation.csv
├── val_predictions_Mamba_adapted_seed42.csv
├── val_predictions_S_Mamba_adapted_seed42.csv
├── val_predictions_EEGMamba_style_EEG_only_seed42.csv
├── val_predictions_Reliability_BiMamba_seed42.csv
├── val_predictions_RACER_BiMamba_v1_seed42.csv
├── val_predictions_RACER_BiMamba_v2_seed42.csv
├── val_best_metrics_by_seed.csv
├── val_mean_sd.csv
├── val_comparison_table.csv
├── val_mean_sd_pretty.txt
├── checkpoints/                         # if requested
│   ├── Mamba_adapted_seed42.pt
│   └── ...
└── features_6Mamba/                     # if requested
    ├── val_embeddings_Mamba_adapted_seed42.npz
    └── ...
```

If `--evaluate_test` is enabled, the script additionally writes test prediction and summary files.

The prediction CSVs include the subject and window identifiers, the true label, predicted seizure probability, and thresholded prediction:

| Column | Meaning |
|---|---|
| `subject` | Subject identifier |
| `dataset_index` | Dataset/recording index |
| `window_index` | Window index |
| `y_true` | Ground-truth binary label |
| `prob_seizure` | Predicted seizure probability |
| `y_pred` | Thresholded binary prediction |

These identifiers are used by the analysis scripts to verify that model comparisons use the same windows.

## 8. Evaluation and publication figures

All evaluation scripts operate on saved prediction files. They do not retrain the models.

### 8.1 Confusion matrices, ROC curves, and training loss

```bash
python -u evaluation/plot_SeizeIT2_6Mamba_CM_ROC_Loss.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --split val \
  --seed 42 \
  --out_dir /path/to/figures_6Mamba_validation \
  --dpi 600
```

Optional arguments:

- `--threshold 0.5`: used only when `y_pred` is absent from a prediction CSV.
- `--font "Times New Roman"`: preferred plotting font.
- `--no_panel_titles`: omit model headings from multi-panel figures.
- `--log_file /path/to/training.log`: use a real console log if the epoch-history CSV is unavailable.
- `--allow_missing_models`: plot only available models. Use this only for exploratory/subset figures, not a six-model comparison.

The script checks model IDs, seeds, window alignment, and (when available) agreement between prediction-derived AUROC and the saved best-validation summary.

Expected outputs include:

- Six-model confusion-matrix grid.
- Combined six-model ROC curve.
- Six individual ROC panels.
- Training-loss overlay and per-model loss panels, when epoch history is available.
- Validation AUROC trajectory, when recorded AUROC history is available.
- `six_model_validation_figure_metrics.csv`.
- Per-model ROC-point and confusion-matrix count CSV files.
- `training_history_used.csv`, when history is available.
- `figure_provenance.json`.

Training losses can have different objective definitions and weighting across architectures. Compare their trajectories within a model; do not interpret absolute loss magnitudes as directly comparable across models.

### 8.2 One-panel six-model ROC comparison

```bash
python -u evaluation/plot_SeizeIT2_six_models_ROC_single.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --split val \
  --seed 42 \
  --out_dir /path/to/figures_six_model_ROC \
  --dpi 600
```

This script requires prediction CSVs for all six models and verifies that the subject/window identifiers and labels are aligned before plotting.

### 8.3 Subject-wise analysis of all six models

```bash
python -u evaluation/plot_SeizeIT2_subjectwise_six_Mamba_integrated.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --split val \
  --seed 42 \
  --threshold 0.5 \
  --dpi 600 \
  --require_all_six \
  --out_dir /path/to/figures_subjectwise_six_models
```

The script calculates per-subject metrics and writes combined subject-level results, summaries, prediction consistency checks, plots, and provenance files.

Subject-wise means are unweighted across subjects with defined values. They are not the same quantity as pooled window-level metrics. Report the aggregation method clearly.

### 8.4 RACER-BiMamba v1 subject-wise analysis

```bash
python -u evaluation/plot_RACER_BiMamba_v1_subjectwise_fixed.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --split val \
  --seed 42 \
  --threshold 0.5 \
  --out_dir /path/to/figures_RACER_v1_subjectwise
```

Alternatively, provide a specific prediction file with `--pred_csv`.

### 8.5 Compare 5-, 10-, and 15-second windows

First complete the three corresponding experiments and save their prediction CSVs in separate result directories. Then run:

```bash
python -u evaluation/plot_SeizeIT2_window_level_5s_10s_15s.py \
  --results_5s /path/to/results_5s \
  --results_10s /path/to/results_10s \
  --results_15s /path/to/results_15s \
  --split val \
  --seed 42 \
  --out_dir /path/to/figures_window_duration \
  --dpi 600
```

The script compares the six model configurations across the three supplied result directories and writes metric summaries, class counts, ROC/PR figures, and confusion-matrix figures. It does not train the 10- or 15-second models.

## 9. Feature export and t-SNE visualization

### 9.1 Export validation features

For a new training run, include both:

```bash
--save_checkpoints --save_features
```

The six-model driver writes:

```text
checkpoints/<MODEL>_seed<SEED>.pt
features_6Mamba/val_embeddings_<MODEL>_seed<SEED>.npz
```

Each NPZ file stores a feature matrix and alignment metadata, including:

- `features`
- `subject`
- `dataset_index`
- `window_index`
- `y_true`
- `feature_layer`
- `feature_selection_method`
- `model`
- `seed`
- `split`

The current automatic feature-capture implementation records the input to the last executed Linear or convolutional projection and pools temporal/spatial dimensions. This is a **provisional pre-classifier representation**. It is not automatically guaranteed to be the intended final fused representation. Inspect each restored model's forward method and confirm the captured layer before describing the t-SNE figure as a visualization of a specific fusion module.

### 9.2 Generate the six-panel t-SNE figure

```bash
python -u visualization/plot_SeizeIT2_six_model_tSNE_publication_clean.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --embeddings_dir /path/to/results_6Mamba_80_20_20_seed42/features_6Mamba \
  --split val \
  --seed 42 \
  --out_dir /path/to/figures_tsne_six_models \
  --max_per_class 1200 \
  --perplexity 30 \
  --pca_components 50 \
  --iterations 1000 \
  --dpi 600
```

The clean publication script defaults to using all windows when `--max_per_class 0` is supplied. Use the same sampling rule and seed for every model.

An alternative t-SNE script is also included:

```bash
python -u visualization/plot_SeizeIT2_six_model_fusion_tsne.py \
  --results_dir /path/to/results_6Mamba_80_20_20_seed42 \
  --embeddings_dir /path/to/results_6Mamba_80_20_20_seed42/features_6Mamba \
  --split val \
  --seed 42 \
  --out_dir /path/to/figures_tsne_six_models_alternative \
  --max_per_class 1200 \
  --perplexity 30 \
  --dpi 600
```

The t-SNE scripts verify that feature files and prediction files refer to matching subjects, windows, and labels. They also verify that the six models use the same selected windows.

**Interpretation:** Each model's t-SNE projection is fitted independently. Coordinates, axes, cluster distances, and spread must not be compared numerically between panels. t-SNE is a descriptive visualization, not a statistical test of model superiority.

### 9.3 Manual feature capture utility

`visualization/capture_SeizeIT2_fusion_features.py` provides a PyTorch forward-hook utility (`FeatureRecorder`) for capturing a chosen model layer. It requires the original model, checkpoint, and validation DataLoader to be supplied by the calling training/evaluation code. The correct layer name must be identified from `model.named_modules()`. Capture the learned hidden representation before the classifier, not final class logits or probabilities.

## 10. Metrics and reporting

The six-model training driver computes the following window-level metrics:

- AUROC
- AUPRC
- Sensitivity
- Specificity
- F1-score
- Balanced accuracy
- Accuracy
- Precision
- Matthews correlation coefficient
- Cohen's kappa
- Negative predictive value
- Brier score

The default classification threshold is 0.5. State the threshold used when reporting threshold-dependent metrics.

The confusion-matrix plotting script uses the saved `y_pred` column when available; otherwise it applies the configured threshold to `prob_seizure`. ROC and precision-recall curves are calculated from predicted probabilities, not hard class labels.

Keep the following result types distinct:

- **Window-level pooled metrics:** all evaluated windows are pooled before calculating the metric.
- **Subject-wise metrics:** metrics are calculated separately for each subject and then summarized across subjects.
- **Across-seed summaries:** means and sample standard deviations are calculated across independent training seeds.

These summaries are not interchangeable.

## 11. Reproducibility and data-integrity safeguards

For a reproducible paper release:

1. Restore the exact model, dataset, preprocessing, and training modules used to produce the reported results.
2. Preserve the original train/validation/test or fold assignment files.
3. Record the random seeds and the exact command line for every run.
4. Save the run configuration, model checkpoints, prediction CSVs, and training logs.
5. Verify that all model comparisons use identical subject/window identities.
6. Select checkpoints and hyperparameters using validation data only.
7. Keep the test set sealed until the final protocol is frozen.
8. Use a new output directory for each independent run. The six-model runner refuses to overwrite an output directory that already contains validation prediction files.
9. Keep the processed-data version, preprocessing parameters, and manifest files with the experiment provenance.
10. Record Python, PyTorch, CUDA, NumPy, pandas, scikit-learn, and Matplotlib versions.

The training script writes `run_config.json`, `subject_split_audit.json`, and `subject_assignment_120.csv` to preserve key run and split information. Retain these files with the final results.

## 12. Source files that must be restored

The current six-model training driver imports the following modules, which are not included in this source snapshot:

```text
run_SeizeIT2_5Mamba_LOSO.py
train_Reliability_MBiM_SeqNet_v2.py
train_RACER_BiMamba_v2.py
```

The screenshot of the intended repository also lists the following model files, which are not included in the current snapshot:

```text
models/
├── Mamba.py
├── S_Mamba.py
├── EEGMamba.py
├── Reliability_BiMamba.py
├── RACER_BiMamba_v1.py
└── RACER_BiMamba_v2.py
```

The original EDF preprocessing and NPZ dataset-generation code is also missing. The exact 20-fold cross-validation driver and fold assignments must be included if the paper reports 20-fold results.

These are not optional documentation files: the missing modules contain essential model and data-loading functionality. The training commands in this README will not run until the required imports and data pipeline have been restored.

## 13. Troubleshooting

### `ModuleNotFoundError`

Check that the three required training modules have been restored and that their directory is included in `PYTHONPATH`:

```bash
export PYTHONPATH="$PWD:$PWD/training:$PWD/models"
```

### Manifest file not found

Check that `--splits_dir` points to a directory containing `fold_1/train_manifest.csv`, `fold_1/val_manifest.csv`, and `fold_1/test_manifest.csv`.

### NPZ file not found

Check the `file` column in each manifest. The training driver must be able to resolve every referenced NPZ file.

### Incorrect channel configuration

The six-model runner expects 2 EEG channels, 1 ECG channel, and 1 EMG channel. Confirm that the processed dataset and manifest refer to the correct synchronized modalities.

### Existing validation predictions in the output directory

Use a new `--out_dir` for a new training run. This prevents accidentally mixing predictions, checkpoints, and feature vectors from different experiments.

### Missing or mismatched prediction files

The evaluation scripts expect the model identifiers and seed in the prediction filenames to match the requested analysis. Check that all six model prediction files are present and that their subject/window keys and labels are aligned.

### t-SNE feature mismatch

Use embeddings and prediction CSVs from the same run, seed, split, and selected checkpoint. Do not attempt to reconstruct learned hidden features from probability-only prediction files.

## 14. Citation

If you use this repository, cite the associated RACER-BiMamba manuscript. Replace the placeholder below with the final published or preprint citation:

```text
[Authors]. [Manuscript title]. [Journal or preprint server]. [Year].
[DOI or persistent URL].
```

Please cite the SeizeIT2 dataset and any baseline architectures according to their original publications and dataset documentation.

## 15. License and data-use statement

No software license is specified in the current source snapshot. Add a license file only after the authors have agreed on the terms under which the code may be reused.

The repository contains code, not the clinical dataset. Users are responsible for obtaining the data through the authorized source and complying with its access, ethics, privacy, and redistribution conditions.

---

## Reproducibility release checklist

Before making the repository public or linking it in the manuscript, confirm all items below:

- [ ] All six model implementations are included.
- [ ] The three imported training modules are included.
- [ ] The exact EDF preprocessing and NPZ generation code is included.
- [ ] The NPZ data schema and manifest-generation procedure are documented.
- [ ] The actual final 20-fold CV code and fold assignments are included if 20-fold results are reported.
- [ ] The final experiment's hyperparameters, seeds, and commands are recorded.
- [ ] The code runs in a clean environment with documented dependencies.
- [ ] The reported metrics can be regenerated from saved predictions.
- [ ] Checkpoints and feature vectors correspond to the same run as the prediction files.
- [ ] No raw clinical recordings, patient-identifiable information, credentials, or restricted files are present.
- [ ] A software license and dataset citation are added.
- [ ] The public repository URL is stable and accessible to reviewers.

**Current package note:** The available snapshot includes the training drivers, evaluation scripts, and visualization utilities listed in Section 4.1. It is a useful starting point for the public repository, but it is not yet the complete executable source release.
"""

out = Path("/mnt/data/README_RACER_BiMamba_SeizeIT2.md")
pypandoc.convert_text(readme, "md", format="md", outputfile=str(out), extra_args=["--standalone"])

snapshot = Path("/mnt/data/RACER_BiMamba_available_code_snapshot")
snapshot.mkdir(parents=True, exist_ok=True)
shutil.copy2(out, snapshot / "README.md")

# Refresh the SHA-256 manifest for the snapshot.
files = sorted(p for p in snapshot.rglob("*") if p.is_file() and p.name != "SHA256SUMS.txt")
with (snapshot / "SHA256SUMS.txt").open("w", encoding="utf-8") as f:
    for p in files:
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        f.write(f"{digest}  {p.relative_to(snapshot).as_posix()}\n")

# Rebuild the archive so the new root README is included.
zip_path = Path("/mnt/data/RACER_BiMamba_available_code_snapshot_WITH_README_NOT_COMPLETE.zip")
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for p in sorted(snapshot.rglob("*")):
        if p.is_file():
            z.write(p, arcname=Path("RACER_BiMamba") / p.relative_to(snapshot))

print(f"Created README: {out}")
print(f"README size: {out.stat().st_size:,} bytes")
print(f"Updated ZIP: {zip_path}")
print(f"ZIP size: {zip_path.stat().st_size:,} bytes")
