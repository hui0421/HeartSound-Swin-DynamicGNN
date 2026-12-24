## Usage

### 1. Install dependencies

Use Python 3.10 and run all commands from the project root.

```bash
python -m pip install -r requirements.txt
```

The optional self-test uses synthetic data and requires no pretrained weights.

```bash
python main8_multilabel.py --self-test
```

A successful run prints `[SELF-TEST] passed`.

### 2. Prepare the data

Training requires precomputed continuous wavelet transform (CWT) images of heart sounds and an Excel workbook with mitral and aortic valve labels. Patient data are not included.

```text
data/
├── labels.xlsx
└── images/
    └── P001/
        ├── AR/01.png     # Apex
        ├── TV/01.png     # Tricuspid area
        ├── PV/01.png     # Pulmonary area
        ├── AV/01.png     # Aortic area
        └── SAV/01.png    # Second aortic area
```

Each patient folder must contain images from at least one of the five sites. The model masks missing sites.

Use one row per patient in the first worksheet of `data/labels.xlsx`. Keep the headers exactly as shown.

| 患者 | 二尖瓣病变 | 主动脉瓣病变 |
| --- | ---: | ---: |
| P001 | 1 | 0 |

The ID in `患者` must match the folder name. Enter `1` if disease is present and `0` if absent. In this example, `P001` has mitral valve disease only. The script treats blank labels as `0`.

### 3. Train and evaluate

```bash
python main8_multilabel.py
```

The script runs five-fold cross-validation by patient. To fill all five folds, at least five eligible patients must share the same label combination.

In `main8_multilabel.py`, edit `CFG` to change the data paths (`DATA_ROOT`, `LABEL_XLSX`) or fold count (`N_FOLDS`). If pretrained Swin-T weights are unavailable, training starts from random weights.

## Results

The script writes results to `outputs_swin_pure_dynamic_gnn_main8_multilabel/`.

| File | Contents |
| --- | --- |
| `cv_aggregate_metrics.json` | Metrics computed from pooled validation predictions |
| `cv_fold_summary.csv` | Best epoch and validation metrics per fold |
| `fold_1/best_model_state_dict.pt` | Best model weights for fold 1 |

Keep split files and prediction tables private because they contain patient IDs.

## Acknowledgments

The Swin-T backbone and its pretrained ImageNet weights come from [TorchVision](https://github.com/pytorch/vision).
