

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


### 5.3 Subject-level split checks

The included six-model driver creates a new subject-level 80/20/20 partition by pooling the subjects in the original train, validation, and test manifests. The current code requires exactly 120 unique subjects:

| New partition | Number of subjects |
|---|---:|
| Training | 80 |
| Validation | 20 |
| Test | 20 |
| **Total** | **120** |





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





```bash
python -m pip freeze > requirements-lock.txt
```






### 7.1 Run a split audit before training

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

**Early stopping:** The included six-model runner executes the requested number of epochs and selects the best validation epoch. It does not implement patience-based early stopping. 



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


