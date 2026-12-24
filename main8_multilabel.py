from __future__ import annotations

import json
import math
import os
import random
import re
import sys
import time
import warnings
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:
    raise RuntimeError(
        "无 pandas / openpyxl\n"
        f"原始错误: {e}"
    )

try:
    from PIL import Image
except Exception as e:
    raise RuntimeError(
        "无 pillow\n"
        f"原始错误: {e}"
    )

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

try:
    from sklearn.metrics import roc_auc_score
except Exception as e:
    raise RuntimeError(
        "无 scikit-learn\n"
        f"原始错误: {e}"
    )

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore", message=r"Glyph .* missing from current font")
except Exception:
    plt = None

try:
    from torchvision import transforms
    from torchvision.models import swin_t
    try:
        from torchvision.models import Swin_T_Weights
    except Exception:
        Swin_T_Weights = None
except Exception as e:
    raise RuntimeError(
        "无 torchvision\n"
        f"原始错误: {e}"
    )

warnings.filterwarnings(
    "ignore",
    message=r"enable_nested_tensor is True, but self.use_nested_tensor is False because encoder_layer.norm_first was True",
    category=UserWarning,
    module=r"torch\.nn\.modules\.transformer",
)


try:
    from paper_figures_utils_main8 import generate_main8_paper_figures
except Exception:
    generate_main8_paper_figures = None

SITE_ORDER = ["AR", "TV", "PV", "AV", "SAV"]
SITE_ALIASES = {
    "AR": ["AR", "apex", "mitral", "心尖", "心尖区", "心尖听诊区", "二尖瓣", "二尖瓣听诊区"],
    "TV": ["TV", "tricuspid", "三尖", "三尖瓣", "三尖瓣区", "三尖瓣听诊区"],
    "PV": ["PV", "pulmonary", "肺动脉", "肺动脉瓣", "肺动脉听诊区", "肺动脉瓣听诊区"],
    "AV": ["AV", "aortic", "主动脉", "主动脉瓣", "主动脉听诊区", "主动脉瓣听诊区"],
    "SAV": ["SAV", "AV2", "aortic2", "Erb", "erb", "主动脉第二", "主动脉第二听诊区", "主动脉第二听诊去", "第二听诊区", "第二主动脉", "erb区"],
}
SITE_PRIORITY = ["SAV", "AV", "PV", "TV", "AR"]

CLASS_NAMES = ["二尖瓣病变", "主动脉瓣病变"]

EVAL_TARGET_NAMES = ["无病(0,0)", "二尖瓣有病", "主动脉有病", "二尖瓣和主动脉同时有病"]
VALVE_TARGET_NAMES = EVAL_TARGET_NAMES
MITRAL_COL_CANDIDATES = ["二尖瓣病变", "二尖瓣疾病"]
AORTIC_COL_CANDIDATES = ["主动脉瓣病变", "主动脉瓣疾病"]
NAME_COL_CANDIDATES = ["姓名", "患者", "姓名/患者"]
ID_COL_CANDIDATES = ["序号", "编号", "ID"]

DEFAULT_NUM_WORKERS = max(2, min(8, (os.cpu_count() or 4) // 2))


@dataclass
class CFG:
    DATA_ROOT: str = "./data/images"
    LABEL_XLSX: str = "./data/labels.xlsx"
    OUT_DIR: str = r"./outputs_swin_pure_dynamic_gnn_main8_multilabel"

    SEED: int = 42
    HOLDOUT_TEST_RATIO: float = 0.20
    N_FOLDS: int = 5

    EPOCHS: int = 60
    BATCH_SIZE: int = 8
    EVAL_BATCH_SIZE: int = 12
    LR: float = 1e-4
    BACKBONE_LR_SCALE: float = 0.20
    WEIGHT_DECAY: float = 1e-4
    WARMUP_EPOCHS: int = 5
    EARLY_STOP_PATIENCE: int = 14
    MIN_EPOCHS_BEFORE_STOP: int = 22

    AMP: bool = True
    AMP_DTYPE: str = "bf16"   # bf16 / fp16
    TF32: bool = True
    ENABLE_CUDA_SDP: bool = True
    NUM_WORKERS: int = DEFAULT_NUM_WORKERS
    PIN_MEMORY: bool = True
    PREFETCH_FACTOR: int = 4
    PERSISTENT_WORKERS: bool = True
    TRAIN_DROP_LAST: bool = True

    USE_CHANNELS_LAST: bool = True
    COMPILE_MODEL: bool = False
    COMPILE_MODE: str = "reduce-overhead"
    TRY_FUSED_ADAMW: bool = True
    AUTO_BATCH_SIZE: bool = True
    BATCH_SIZE_CANDIDATES: Tuple[int, ...] = (12, 8, 6, 4, 2)

    IMAGE_SIZE: int = 224
    NUM_LABELS: int = 2
    IMAGE_DIM: int = 768
    SITE_EMB_DIM: int = 32
    NODE_DIM: int = 256
    GAT_HIDDEN_DIM: int = 256
    GAT_LAYERS: int = 2
    GAT_HEADS: int = 4

    DYNAMIC_TOPK: int = 3
    DYNAMIC_GRAPH_TEMPERATURE: float = 1.0
    SAVE_LAST_DYNAMIC_ADJ: bool = True

    DROP_RATE: float = 0.20
    NODE_DROPOUT_P: float = 0.05

    PRETRAINED_SWIN: bool = True
    FREEZE_SWIN_STAGES: int = 0

    USE_CLASS_WEIGHT: bool = True
    CLASS_WEIGHT_MODE: str = "manual"
    MANUAL_POS_WEIGHT: Tuple[float, float] = (1.00, 1.25)

    USE_WEIGHTED_SAMPLER: bool = True
    SAMPLER_WEIGHT_MODE: str = "manual"

    MANUAL_SAMPLER_WEIGHT: Tuple[float, float, float, float] = (0.45, 1.15, 2.50, 1.10)
    SAMPLER_POWER: float = 1.0

    USE_FOCAL_LOSS: bool = False
    FOCAL_GAMMA: float = 1.5
    LABEL_SMOOTHING: float = 0.05

    BEST_W_MACRO_F1: float = 0.50
    BEST_W_MITRAL_F1: float = 0.15
    BEST_W_AORTIC_F1: float = 0.15
    BEST_W_MIXED_F1: float = 0.15
    BEST_W_VALVE_ACC: float = 0.00

    CWT_AS_GRAY3: bool = False
    IMAGE_EXTS: Tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


def format_seconds(sec: float) -> str:
    sec = int(sec)
    h = sec // 3600
    m = (sec % 3600) // 60
    s = sec % 60
    return f"{h:02d}:{m:02d}:{s:02d}"


def pick_autocast_dtype(cfg: CFG):
    return torch.bfloat16 if cfg.AMP_DTYPE.lower() == "bf16" else torch.float16


def _dataloader_kwargs(cfg: CFG) -> dict:
    kw = dict(num_workers=cfg.NUM_WORKERS, pin_memory=cfg.PIN_MEMORY)
    if cfg.NUM_WORKERS > 0:
        kw["prefetch_factor"] = cfg.PREFETCH_FACTOR
        kw["persistent_workers"] = cfg.PERSISTENT_WORKERS
    return kw


def _round_nested_for_report(x, ndigits: int = 2):
    if isinstance(x, np.ndarray):
        return [_round_nested_for_report(v, ndigits) for v in x.tolist()]
    if isinstance(x, torch.Tensor):
        return _round_nested_for_report(x.detach().cpu().tolist(), ndigits)
    if isinstance(x, dict):
        return {k: _round_nested_for_report(v, ndigits) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round_nested_for_report(v, ndigits) for v in x]
    if isinstance(x, (np.floating, float)):
        return round(float(x), ndigits)
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def dump_json(obj, path: str, round_ndigits: Optional[int] = None):
    def _to_jsonable(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
        if isinstance(x, dict):
            return {k: _to_jsonable(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_to_jsonable(v) for v in x]
        if isinstance(x, (np.floating, np.integer)):
            return x.item()
        return x

    obj = _to_jsonable(obj)
    if round_ndigits is not None:
        obj = _round_nested_for_report(obj, round_ndigits)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# 1) Label parsing
# =========================
def detect_columns(df: "pd.DataFrame") -> Tuple[str, Optional[str], str, str]:
    name_col = None
    for c in NAME_COL_CANDIDATES:
        if c in df.columns:
            name_col = c
            break
    if name_col is None:
        raise ValueError(f"label.xlsx 缺少姓名列，当前列={df.columns.tolist()}")

    id_col = None
    for c in ID_COL_CANDIDATES:
        if c in df.columns:
            id_col = c
            break

    mitral_col = None
    for c in MITRAL_COL_CANDIDATES:
        if c in df.columns:
            mitral_col = c
            break

    aortic_col = None
    for c in AORTIC_COL_CANDIDATES:
        if c in df.columns:
            aortic_col = c
            break

    if mitral_col is None or aortic_col is None:
        raise ValueError(
            "未找到多标签分类所需的原始标签列。"
            f"当前列={df.columns.tolist()}；"
            f"需要包含二尖瓣列{MITRAL_COL_CANDIDATES}和主动脉瓣列{AORTIC_COL_CANDIDATES}。"
        )
    return name_col, id_col, mitral_col, aortic_col


def map_binary_labels_to_multilabel(mitral: int, aortic: int):
    """
    多标签目标:
      label[0] = 二尖瓣病变
      label[1] = 主动脉瓣病变

    (0,0)->[0,0]
    (1,0)->[1,0]
    (0,1)->[0,1]
    (1,1)->[1,1]
    """
    return [int(mitral), int(aortic)]


def build_label_maps(cfg: CFG):
    df = pd.read_excel(cfg.LABEL_XLSX)
    name_col, id_col, mitral_col, aortic_col = detect_columns(df)

    df = df.dropna(subset=[name_col]).copy()
    df[name_col] = df[name_col].astype(str).str.strip()
    if id_col is not None:
        df[id_col] = df[id_col].astype(str).str.strip()

    name2y: Dict[str, list] = {}
    id2y: Dict[str, list] = {}
    bad_label_rows = 0

    for _, r in df.iterrows():
        name = str(r[name_col]).strip()
        mitral = int(r[mitral_col]) if pd.notna(r[mitral_col]) else 0
        aortic = int(r[aortic_col]) if pd.notna(r[aortic_col]) else 0
        y = map_binary_labels_to_multilabel(mitral, aortic)
        if y is None:
            bad_label_rows += 1
            continue
        name2y[name] = y
        if id_col is not None:
            idx = str(r[id_col]).strip()
            if idx:
                id2y[idx] = y

    # 这里的 usable_label_rows 会保留 (0,0)，不再排除无病样本。
    raw_pair_counts = {
        "(0,0)": int(((df[mitral_col].fillna(0).astype(int) == 0) & (df[aortic_col].fillna(0).astype(int) == 0)).sum()),
        "(1,0)": int(((df[mitral_col].fillna(0).astype(int) == 1) & (df[aortic_col].fillna(0).astype(int) == 0)).sum()),
        "(0,1)": int(((df[mitral_col].fillna(0).astype(int) == 0) & (df[aortic_col].fillna(0).astype(int) == 1)).sum()),
        "(1,1)": int(((df[mitral_col].fillna(0).astype(int) == 1) & (df[aortic_col].fillna(0).astype(int) == 1)).sum()),
    }
    print(f"[LABEL MAP] usable_label_rows={len(name2y)} | bad_label_rows={bad_label_rows}")
    print(f"[LABEL MAP] raw_pair_counts={raw_pair_counts}")
    print(
        "[LABEL MAP] eval_target_counts="
        f"无病(0,0)={raw_pair_counts['(0,0)']} | "
        f"二尖瓣有病={raw_pair_counts['(1,0)'] + raw_pair_counts['(1,1)']} | "
        f"主动脉有病={raw_pair_counts['(0,1)'] + raw_pair_counts['(1,1)']} | "
        f"二尖瓣和主动脉同时有病={raw_pair_counts['(1,1)']}"
    )
    return name2y, id2y, list(CLASS_NAMES)


def resolve_label(key: str, name2y: Dict[str, list], id2y: Dict[str, list]) -> Optional[List[int]]:
    k = str(key).strip()
    if not k:
        return None
    if k in name2y:
        return name2y[k]
    if k in id2y:
        return id2y[k]
    m = re.match(r"^(\d+)", k)
    if m and m.group(1) in id2y:
        return id2y[m.group(1)]
    for sep in ["_", "-", " "]:
        if sep in k:
            left, right = k.split(sep, 1)
            left, right = left.strip(), right.strip()
            if right in name2y:
                return name2y[right]
            if left in id2y:
                return id2y[left]
    return None


# =========================
# 2) Dataset scan
# =========================
@dataclass
class PatientSample:
    patient: str
    site_image_paths: Dict[str, List[str]]
    y: list


def _normalize_site_text(s: str) -> str:
    return re.sub(r"[\s_\-()（）\[\]【】{}，,。:：;；]+", "", str(s)).lower()


def _ascii_short_alias(alias: str) -> bool:
    return alias.isascii() and len(alias) <= 3


def _alias_match(text: str, alias: str) -> bool:
    nt = _normalize_site_text(text)
    na = _normalize_site_text(alias)
    if not nt or not na:
        return False
    if _ascii_short_alias(alias):
        return nt == na or nt.startswith(na)
    return nt == na or nt.startswith(na) or na in nt


def _detect_site_from_path(path: str, patient_dir: str) -> Optional[str]:
    rel = os.path.relpath(path, patient_dir)
    parts = [p for p in re.split(r"[\\/]+", rel) if p]
    basename = os.path.splitext(os.path.basename(path))[0]
    candidates = parts + [basename, rel]
    for site in SITE_PRIORITY:
        aliases = SITE_ALIASES[site]
        for c in candidates:
            for a in aliases:
                if _alias_match(c, a):
                    return site
    return None


def _scan_patient_files(patient_dir: str, cfg: CFG):
    image_map = {s: [] for s in SITE_ORDER}
    for root, _, files in os.walk(patient_dir):
        for fn in sorted(files):
            path = os.path.join(root, fn)
            ext = os.path.splitext(fn)[1].lower()
            if ext not in cfg.IMAGE_EXTS:
                continue
            site = _detect_site_from_path(path, patient_dir)
            if site is None:
                continue
            image_map[site].append(path)
    return image_map


def scan_dataset(cfg: CFG) -> Tuple[List[PatientSample], List[str]]:
    if not os.path.exists(cfg.DATA_ROOT):
        raise FileNotFoundError(f"DATA_ROOT 不存在: {cfg.DATA_ROOT}")
    if not os.path.exists(cfg.LABEL_XLSX):
        raise FileNotFoundError(f"LABEL_XLSX 不存在: {cfg.LABEL_XLSX}")

    name2y, id2y, label_cols = build_label_maps(cfg)
    samples: List[PatientSample] = []
    total_patients = 0
    no_label = 0
    no_site = 0

    for patient_dir in sorted(os.listdir(cfg.DATA_ROOT)):
        full = os.path.join(cfg.DATA_ROOT, patient_dir)
        if not os.path.isdir(full):
            continue
        total_patients += 1
        patient = str(patient_dir).strip()

        y = resolve_label(patient, name2y, id2y)
        if y is None:
            no_label += 1
            continue

        img_map = _scan_patient_files(full, cfg)
        valid_sites = sum(int(len(img_map[s]) > 0) for s in SITE_ORDER)
        if valid_sites == 0:
            no_site += 1
            continue

        samples.append(PatientSample(patient=patient, site_image_paths=img_map, y=y))

    if len(samples) == 0:
        raise RuntimeError(
            "没有扫描到可用患者。请检查：\n"
            "1) DATA_ROOT 是否指向患者文件夹那一层；\n"
            "2) 患者文件夹名是否能与 label.xlsx 匹配；\n"
            "3) CWT 图片是否放在 AR/TV/PV/AV/SAV 子文件夹，或文件/文件夹名中包含可识别的中英文听诊区名称。"
        )

    print(
        f"[SCAN] total_patient_dirs={total_patients} | usable={len(samples)} | "
        f"no_label_or_bad_label={no_label} | no_site={no_site}"
    )
    return samples, label_cols


# =========================
# 3) Patient split
# =========================
def split_holdout_test(samples: List[PatientSample], seed: int, test_ratio: float):
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"HOLDOUT_TEST_RATIO 必须在 (0,1) 之间，当前={test_ratio}")
    if len(samples) < 3:
        raise RuntimeError("患者数量至少需要 3 个，才能划分 trainval/test。")

    rng = random.Random(seed)
    by_class: Dict[str, List[str]] = {}
    for s in samples:
        # multi-label stratification: use disease combination as split key
        label_key = f"{int(s.y[0])}_{int(s.y[1])}"
        by_class.setdefault(label_key, []).append(s.patient)

    test_p = set()
    for _, pats in sorted(by_class.items()):
        pats = pats.copy()
        rng.shuffle(pats)
        if len(pats) <= 1:
            n_test_cls = 0
        else:
            n_test_cls = int(round(len(pats) * test_ratio))
            if len(pats) >= 3:
                n_test_cls = max(1, n_test_cls)
            n_test_cls = min(n_test_cls, len(pats) - 1)
        test_p.update(pats[:n_test_cls])

    all_pats = [s.patient for s in samples]
    if len(test_p) == 0:
        pats = all_pats.copy()
        rng.shuffle(pats)
        test_p.add(pats[0])

    trainval_p = set(all_pats) - test_p
    while len(trainval_p) < 2 and len(test_p) > 1:
        p = sorted(list(test_p))[0]
        test_p.remove(p)
        trainval_p.add(p)

    trainval_s = [s for s in samples if s.patient in trainval_p]
    test_s = [s for s in samples if s.patient in test_p]

    if len(trainval_s) < 2 or len(test_s) < 1:
        raise RuntimeError(f"划分失败：trainval={len(trainval_s)}, test={len(test_s)}。")

    split_info = {
        "trainval_patients": sorted(list(trainval_p)),
        "test_patients": sorted(list(test_p)),
        "counts": {"trainval": len(trainval_s), "test": len(test_s)},
        "label_counts_trainval": {
            "二尖瓣病变": int(sum(int(s.y[0]) for s in trainval_s)),
            "主动脉瓣病变": int(sum(int(s.y[1]) for s in trainval_s)),
        },
        "label_counts_test": {
            "二尖瓣病变": int(sum(int(s.y[0]) for s in test_s)),
            "主动脉瓣病变": int(sum(int(s.y[1]) for s in test_s)),
        },
    }
    return trainval_s, test_s, split_info


def build_kfold_splits(samples: List[PatientSample], n_folds: int, seed: int):
    if n_folds < 2:
        raise ValueError("N_FOLDS 必须 >= 2")
    if len(samples) < n_folds:
        raise RuntimeError(f"剩余 trainval 患者数={len(samples)}，不足以做 {n_folds} 折交叉验证。")

    rng = random.Random(seed)
    by_class: Dict[str, List[str]] = {}
    for s in samples:
        # multi-label stratification: use disease combination as split key
        label_key = f"{int(s.y[0])}_{int(s.y[1])}"
        by_class.setdefault(label_key, []).append(s.patient)

    fold_buckets = [[] for _ in range(n_folds)]
    for _, pats in sorted(by_class.items()):
        pats = pats.copy()
        rng.shuffle(pats)
        for i, p in enumerate(pats):
            fold_buckets[i % n_folds].append(p)

    all_patients = [s.patient for s in samples]
    folds = []
    for i in range(n_folds):
        val_patients = sorted(fold_buckets[i])
        val_set = set(val_patients)
        train_patients = sorted([p for p in all_patients if p not in val_set])
        train_set = set(train_patients)

        train_s = [s for s in samples if s.patient in train_set]
        val_s = [s for s in samples if s.patient in val_set]
        if len(train_s) == 0 or len(val_s) == 0:
            raise RuntimeError(f"第 {i + 1} 折划分失败：train={len(train_s)}, val={len(val_s)}")

        folds.append({
            "fold": i + 1,
            "train_patients": train_patients,
            "val_patients": val_patients,
            "train_samples": train_s,
            "val_samples": val_s,
            "counts": {"train": len(train_s), "val": len(val_s)},
        })
    return folds


# =========================
# 4) Dataset
# =========================
class CWTImageOnlyDataset(Dataset):
    def __init__(self, samples: List[PatientSample], cfg: CFG, train: bool = False):
        self.samples = samples
        self.cfg = cfg
        self.train = train
        self.train_tfm = self._build_train_transform(cfg)
        self.eval_tfm = self._build_eval_transform(cfg)

    def __len__(self):
        return len(self.samples)

    @staticmethod
    def _build_train_transform(cfg: CFG):
        tfms = [
            transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
            transforms.RandomAffine(degrees=0, translate=(0.03, 0.03), scale=(0.95, 1.05)),
            transforms.ColorJitter(brightness=0.08, contrast=0.12, saturation=0.02, hue=0.00),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.10), ratio=(0.3, 3.3), value="random"),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
        return transforms.Compose(tfms)

    @staticmethod
    def _build_eval_transform(cfg: CFG):
        return transforms.Compose([
            transforms.Resize((cfg.IMAGE_SIZE, cfg.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def _pick_path(self, paths: List[str]) -> Optional[str]:
        if not paths:
            return None
        return random.choice(paths) if self.train else paths[0]

    def _open_image(self, path: str) -> Image.Image:
        with Image.open(path) as src_img:
            if self.cfg.CWT_AS_GRAY3:
                gray = src_img.convert("L")
                img = Image.merge("RGB", (gray, gray, gray))
            else:
                img = src_img.convert("RGB")
            return img.copy()

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        images, mask = [], []

        for site in SITE_ORDER:
            img_path = self._pick_path(s.site_image_paths.get(site, []))
            if img_path is None:
                img = torch.zeros(3, self.cfg.IMAGE_SIZE, self.cfg.IMAGE_SIZE, dtype=torch.float32)
                valid = 0.0
            else:
                pil = self._open_image(img_path)
                img = self.train_tfm(pil) if self.train else self.eval_tfm(pil)
                valid = 1.0
            images.append(img)
            mask.append(valid)

        return {
            "images": torch.stack(images, 0),
            "mask": torch.tensor(mask, dtype=torch.float32),
            "label": torch.tensor(s.y, dtype=torch.float32),
            "patient": s.patient,
        }

    @staticmethod
    def collate_fn(batch):
        return {
            "images": torch.stack([b["images"] for b in batch], 0),
            "mask": torch.stack([b["mask"] for b in batch], 0),
            "label": torch.stack([b["label"] for b in batch], 0),
            "patient": [b["patient"] for b in batch],
        }


# =========================
# 5) Model
# =========================
class SwinFeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True, freeze_stages: int = 0):
        super().__init__()
        if pretrained and Swin_T_Weights is not None:
            try:
                model = swin_t(weights=Swin_T_Weights.IMAGENET1K_V1)
            except Exception as exc:
                print(f"[INFO] 预训练 Swin 权重不可用，改用随机初始化：{exc}")
                model = swin_t(weights=None)
        else:
            model = swin_t(weights=None)
        in_features = model.head.in_features
        model.head = nn.Identity()
        self.model = model
        self.out_dim = in_features

        if freeze_stages > 0:
            for i, m in enumerate(self.model.features):
                if i < freeze_stages:
                    for p in m.parameters():
                        p.requires_grad = False

    def forward(self, x):
        return self.model(x)


class SiteNodeEncoder(nn.Module):
    def __init__(self, img_dim: int, site_emb_dim: int, node_dim: int, drop: float):
        super().__init__()
        self.img_proj = nn.Sequential(
            nn.Linear(img_dim, node_dim),
            nn.GELU(),
            nn.LayerNorm(node_dim),
        )
        self.site_proj = nn.Sequential(
            nn.Linear(site_emb_dim, node_dim),
            nn.GELU(),
            nn.LayerNorm(node_dim),
        )
        self.presence = nn.Sequential(
            nn.Linear(1, node_dim),
            nn.GELU(),
            nn.LayerNorm(node_dim),
        )
        self.out = nn.Sequential(
            nn.Linear(node_dim, node_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.LayerNorm(node_dim),
        )

    def forward(self, img_feat: torch.Tensor, site_feat: torch.Tensor, mask: torch.Tensor):
        x = self.img_proj(img_feat) + self.site_proj(site_feat) + self.presence(mask.unsqueeze(-1))
        return self.out(x)


class DynamicGraphConstructor(nn.Module):
    """
    样本级纯动态图构建模块。

    输入每个患者的 5 个听诊区节点特征 x=[AR,TV,PV,AV,SAV]，
    完全根据当前节点表示自适应生成动态邻接矩阵。

    这个版本已经去掉固定左心先验图引导：
      1) 每个患者一张动态图；
      2) 每一层 GNN 中，随着节点特征更新而重新计算边权；
      3) 缺失听诊区由 mask 屏蔽；
      4) 不再使用手工设定的 AR/AV/SAV 等固定临床边权。
    """
    def __init__(self, dim: int, topk: int = 3, temperature: float = 1.0):
        super().__init__()
        hidden = max(32, dim // 2)
        self.q = nn.Linear(dim, hidden, bias=False)
        self.k = nn.Linear(dim, hidden, bias=False)
        self.topk = int(topk)
        self.temperature = max(float(temperature), 1e-3)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """
        x: [B,N,C]
        mask: [B,N]
        return dynamic_adj: [B,N,N]
        """
        b, n, _ = x.shape
        valid = (mask.unsqueeze(1) * mask.unsqueeze(2)).bool()

        q = F.normalize(self.q(x), dim=-1)
        k = F.normalize(self.k(x), dim=-1)
        logits = torch.matmul(q, k.transpose(-2, -1)) / self.temperature
        logits = logits.masked_fill(~valid, -1e4)


        if 0 < self.topk < n:
            topk_val, topk_idx = torch.topk(logits, k=self.topk, dim=-1)
            keep = torch.zeros_like(logits, dtype=torch.bool)
            keep.scatter_(-1, topk_idx, True)
            keep = keep & valid
            logits = logits.masked_fill(~keep, -1e4)

        adj = torch.softmax(logits, dim=-1)
        adj = adj * valid.float()

        eye = torch.eye(n, device=x.device, dtype=adj.dtype).unsqueeze(0)
        adj = adj + eye * mask.unsqueeze(-1) * 1e-6
        adj = adj / torch.clamp(adj.sum(dim=-1, keepdim=True), min=1e-6)
        return adj


class DynamicGraphAttention(nn.Module):
    """
    纯动态图注意力传播层：
    - 先由 DynamicGraphConstructor 根据当前节点特征生成患者级动态邻接矩阵；
    - 再在动态边权引导下进行注意力消息传递；
    - 每一层都会重新生成 adj，因此属于动态 GNN，而不是固定 GAT。
    """
    def __init__(self, dim: int, heads: int, drop: float, topk: int, temperature: float):
        super().__init__()
        if dim % heads != 0:
            raise ValueError(f"NODE_DIM={dim} 必须能被 GAT_HEADS={heads} 整除")
        self.graph_constructor = DynamicGraphConstructor(
            dim=dim,
            topk=topk,
            temperature=temperature,
        )
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm1 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(dim * 2, dim),
            nn.Dropout(drop),
        )
        self.norm2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(drop)
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        b, n, c = x.shape
        h = self.heads
        d = c // h

        adj = self.graph_constructor(x, mask)

        q = self.q(x).view(b, n, h, d).transpose(1, 2)
        k = self.k(x).view(b, n, h, d).transpose(1, 2)
        v = self.v(x).view(b, n, h, d).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        edge_ok = (adj > 0).unsqueeze(1)
        dynamic_bias = torch.log(torch.clamp(adj, min=1e-6)).unsqueeze(1)
        attn = attn + dynamic_bias
        attn = attn.masked_fill(~edge_ok, -1e4)

        valid_src = mask[:, None, None, :].bool()
        attn = attn.masked_fill(~valid_src, -1e4)
        attn = torch.softmax(attn, dim=-1)
        attn = self.drop(attn)

        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(b, n, c)
        y = self.proj(y)
        y = F.gelu(y)
        y = self.drop(y)
        y = y * mask.unsqueeze(-1)

        x = self.norm1(x + y)
        x = self.norm2(x + self.ffn(x))
        x = x * mask.unsqueeze(-1)
        return x, adj



class DynamicGNNPatientHead(nn.Module):
    """
    五听诊区 CWT 图像 + Swin + 纯动态图神经网络 + 两标签分类头。

    输入仍然只需要 CWT 图像，不强制需要 wav：
      images: [B, 5, 3, H, W]，五个节点分别是 AR/TV/PV/AV/SAV
      mask:   [B, 5]，缺失听诊区置 0
    """
    def __init__(self, cfg: CFG):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = SwinFeatureExtractor(cfg.PRETRAINED_SWIN, cfg.FREEZE_SWIN_STAGES)
        self.site_embedding = nn.Embedding(len(SITE_ORDER), cfg.SITE_EMB_DIM)
        self.node_encoder = SiteNodeEncoder(self.image_encoder.out_dim, cfg.SITE_EMB_DIM, cfg.NODE_DIM, cfg.DROP_RATE)
        self.dynamic_gnn_layers = nn.ModuleList([
            DynamicGraphAttention(
                dim=cfg.NODE_DIM,
                heads=cfg.GAT_HEADS,
                drop=cfg.DROP_RATE,
                topk=cfg.DYNAMIC_TOPK,
                temperature=cfg.DYNAMIC_GRAPH_TEMPERATURE,
            )
            for _ in range(cfg.GAT_LAYERS)
        ])
        self.importance = nn.Sequential(
            nn.Linear(cfg.NODE_DIM, cfg.NODE_DIM // 2),
            nn.GELU(),
            nn.Dropout(cfg.DROP_RATE),
            nn.Linear(cfg.NODE_DIM // 2, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(cfg.NODE_DIM, cfg.GAT_HIDDEN_DIM),
            nn.GELU(),
            nn.Dropout(cfg.DROP_RATE),
            nn.Linear(cfg.GAT_HIDDEN_DIM, cfg.NUM_LABELS),
        )
        self.last_dynamic_adj = None

    def _node_dropout(self, mask: torch.Tensor) -> torch.Tensor:
        if (not self.training) or self.cfg.NODE_DROPOUT_P <= 0:
            return mask
        keep = (torch.rand_like(mask) > self.cfg.NODE_DROPOUT_P).float()
        out = mask * keep
        all_zero = out.sum(dim=1, keepdim=True) < 0.5
        out = torch.where(all_zero, mask, out)
        return out

    def forward(self, images: torch.Tensor, mask: torch.Tensor, return_features: bool = False):
        b, n, c, h, w = images.shape
        img_in = images.reshape(b * n, c, h, w)
        if self.cfg.USE_CHANNELS_LAST and img_in.device.type == "cuda":
            img_in = img_in.contiguous(memory_format=torch.channels_last)
        img_feat = self.image_encoder(img_in).view(b, n, -1)

        site_idx = torch.arange(n, device=images.device)
        site_feat = self.site_embedding(site_idx).unsqueeze(0).expand(b, n, -1)

        work_mask = self._node_dropout(mask)
        x = self.node_encoder(img_feat, site_feat, work_mask)
        x = x * work_mask.unsqueeze(-1)

        dynamic_adj = None
        for layer in self.dynamic_gnn_layers:
            x, dynamic_adj = layer(x, work_mask)

        if self.cfg.SAVE_LAST_DYNAMIC_ADJ:
            self.last_dynamic_adj = dynamic_adj.detach()

        alpha = self.importance(x).squeeze(-1)
        alpha = alpha.masked_fill(work_mask < 0.5, -1e4)
        alpha = torch.softmax(alpha, dim=-1)
        patient_feat = torch.sum(x * alpha.unsqueeze(-1), dim=1)
        logits = self.classifier(patient_feat)

        if return_features:
            return logits, patient_feat

        return logits





# =========================
# 6) Multi-label metrics / losses
# =========================
COMBINATION_NAMES = ["无病(0,0)", "二尖瓣(1,0)", "主动脉(0,1)", "混合(1,1)"]
PLOT_TARGET_NAMES = ["Normal", "Mitral", "Aortic", "Mitral+Aortic"]


def _validate_multilabel_arrays(prob: np.ndarray, true: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    prob = np.asarray(prob, dtype=np.float32)
    true = np.asarray(true, dtype=np.int32)
    if prob.ndim != 2 or true.ndim != 2:
        raise ValueError(f"prob 和 true 必须都是二维数组，当前 prob={prob.shape}, true={true.shape}")
    if prob.shape != true.shape:
        raise ValueError(f"prob 与 true 形状必须一致，当前 prob={prob.shape}, true={true.shape}")
    if prob.shape[1] != 2:
        raise ValueError(f"多标签输出必须为 [N,2]，当前={prob.shape}")
    if not np.isfinite(prob).all():
        raise ValueError("prob 中存在 NaN 或 Inf")
    if np.any((prob < 0.0) | (prob > 1.0)):
        raise ValueError("prob 必须是 sigmoid 后的 [0,1] 概率")
    if np.any((true != 0) & (true != 1)):
        raise ValueError("true 只能包含 0/1")
    return prob, true


def compute_binary_metrics_np(
    pred_pos: np.ndarray,
    true_pos: np.ndarray,
    score_pos: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    pred_pos = np.asarray(pred_pos).astype(bool).reshape(-1)
    true_pos = np.asarray(true_pos).astype(bool).reshape(-1)
    if pred_pos.shape != true_pos.shape:
        raise ValueError(f"pred_pos 与 true_pos 长度不一致：{pred_pos.shape} vs {true_pos.shape}")

    tp = int(np.logical_and(pred_pos, true_pos).sum())
    tn = int(np.logical_and(~pred_pos, ~true_pos).sum())
    fp = int(np.logical_and(pred_pos, ~true_pos).sum())
    fn = int(np.logical_and(~pred_pos, true_pos).sum())
    n = int(true_pos.size)
    ovr_acc = (tp + tn) / max(n, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 0.0 if precision + recall <= 1e-12 else 2.0 * precision * recall / (precision + recall)

    auc = float("nan")
    if score_pos is not None:
        score = np.asarray(score_pos, dtype=np.float32).reshape(-1)
        if score.shape != true_pos.shape:
            raise ValueError(f"score_pos 与 true_pos 长度不一致：{score.shape} vs {true_pos.shape}")
        if np.unique(true_pos.astype(np.int32)).size >= 2:
            auc = float(roc_auc_score(true_pos.astype(np.int32), score))

    return {
        "acc": float(recall),
        "class_acc": float(recall),
        "acc_ref_ovr": float(ovr_acc),
        "prec": float(precision),
        "precision": float(precision),
        "rec": float(recall),
        "recall": float(recall),
        "f1": float(f1),
        "auc": auc,
        "support": int(true_pos.sum()),
        "pred_count": int(pred_pos.sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "n": n,
    }


def compute_label_metrics_np(prob: np.ndarray, true: np.ndarray, threshold: float = 0.5) -> Dict[str, Dict[str, float]]:
    prob, true = _validate_multilabel_arrays(prob, true)
    pred = (prob >= float(threshold)).astype(np.int32)
    return {
        "二尖瓣病变": compute_binary_metrics_np(pred[:, 0], true[:, 0], prob[:, 0]),
        "主动脉瓣病变": compute_binary_metrics_np(pred[:, 1], true[:, 1], prob[:, 1]),
    }


def compute_target_metrics_np(prob: np.ndarray, true: np.ndarray, threshold: float = 0.5) -> Dict[str, Dict[str, float]]:
    prob, true = _validate_multilabel_arrays(prob, true)
    pred = (prob >= float(threshold)).astype(np.int32)

    true_normal = np.all(true == np.array([0, 0]), axis=1)
    pred_normal = np.all(pred == np.array([0, 0]), axis=1)
    score_normal = (1.0 - prob[:, 0]) * (1.0 - prob[:, 1])

    true_mixed = np.all(true == np.array([1, 1]), axis=1)
    pred_mixed = np.all(pred == np.array([1, 1]), axis=1)
    score_mixed = prob[:, 0] * prob[:, 1]

    return {
        "无病(0,0)": compute_binary_metrics_np(pred_normal, true_normal, score_normal),
        "二尖瓣有病": compute_binary_metrics_np(pred[:, 0], true[:, 0], prob[:, 0]),
        "主动脉有病": compute_binary_metrics_np(pred[:, 1], true[:, 1], prob[:, 1]),
        "二尖瓣和主动脉同时有病": compute_binary_metrics_np(pred_mixed, true_mixed, score_mixed),
    }


def compute_derived_eval_metrics_from_4class(prob: np.ndarray, true_cls: np.ndarray) -> Dict[str, Dict[str, float]]:
    return compute_target_metrics_np(prob, true_cls)


def compute_metrics_np(prob: np.ndarray, true_cls: np.ndarray, num_classes: int = 2) -> Dict[str, Dict[str, float]]:
    if int(num_classes) != 2:
        raise ValueError(f"多标签任务 NUM_LABELS 必须为 2，当前={num_classes}")
    return compute_label_metrics_np(prob, true_cls)


def compute_multilabel_overall_metrics(prob: np.ndarray, true: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    prob, true = _validate_multilabel_arrays(prob, true)
    pred = (prob >= float(threshold)).astype(np.int32)

    subset_acc = float(np.mean(np.all(pred == true, axis=1)))
    hamming_acc = float(np.mean(pred == true))

    tp = int(((pred == 1) & (true == 1)).sum())
    fp = int(((pred == 1) & (true == 0)).sum())
    fn = int(((pred == 0) & (true == 1)).sum())
    micro_prec = tp / max(tp + fp, 1)
    micro_rec = tp / max(tp + fn, 1)
    micro_f1 = 0.0 if micro_prec + micro_rec <= 1e-12 else 2 * micro_prec * micro_rec / (micro_prec + micro_rec)

    label_metrics = compute_label_metrics_np(prob, true, threshold)
    macro_prec = float(np.mean([m["prec"] for m in label_metrics.values()]))
    macro_rec = float(np.mean([m["rec"] for m in label_metrics.values()]))
    macro_f1 = float(np.mean([m["f1"] for m in label_metrics.values()]))
    auc_values = [m["auc"] for m in label_metrics.values() if np.isfinite(m["auc"])]

    return {
        "n_samples": int(true.shape[0]),
        "subset_accuracy": subset_acc,
        "exact_match_accuracy": subset_acc,
        "hamming_accuracy": hamming_acc,
        "micro_precision": float(micro_prec),
        "micro_recall": float(micro_rec),
        "micro_f1": float(micro_f1),
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "macro_f1": macro_f1,
        "macro_auc": float(np.mean(auc_values)) if auc_values else float("nan"),
    }


def _combination_index(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.int32)
    if y.ndim != 2 or y.shape[1] != 2:
        raise ValueError(f"组合标签必须为 [N,2]，当前={y.shape}")
    # 顺序：00, 10, 01, 11。
    return (y[:, 0] + 2 * y[:, 1]).astype(np.int32)


def compute_combination_confusion_matrix(prob: np.ndarray, true: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    prob, true = _validate_multilabel_arrays(prob, true)
    pred = (prob >= float(threshold)).astype(np.int32)
    true_idx = _combination_index(true)
    pred_idx = _combination_index(pred)
    cm = np.zeros((4, 4), dtype=np.int32)
    np.add.at(cm, (true_idx, pred_idx), 1)
    return cm


def compute_combination_metrics_from_cm(cm: np.ndarray) -> Dict:
    cm = np.asarray(cm, dtype=np.int32)
    if cm.shape != (4, 4):
        raise ValueError(f"组合混淆矩阵必须是 4x4，当前={cm.shape}")
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_count = cm.sum(axis=0).astype(np.float64)
    precision = tp / np.clip(pred_count, 1.0, None)
    recall = tp / np.clip(support, 1.0, None)
    f1 = 2.0 * precision * recall / np.clip(precision + recall, 1e-12, None)
    total = int(cm.sum())
    weights = support / max(total, 1)
    return {
        "cm": cm,
        "overall_acc": float(tp.sum() / max(total, 1)),
        "prec": precision.astype(np.float32),
        "rec": recall.astype(np.float32),
        "f1": f1.astype(np.float32),
        "macro_prec": float(np.mean(precision)),
        "macro_rec": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_f1": float(np.sum(f1 * weights)),
        "support": support.astype(np.int32),
        "pred_count": pred_count.astype(np.int32),
        "n": total,
    }


def compute_multilabel_mean_metrics(target_metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    values = [target_metrics[name] for name in VALVE_TARGET_NAMES]
    return {
        "mean_prec": float(np.mean([m["prec"] for m in values])),
        "mean_rec": float(np.mean([m["rec"] for m in values])),
        "mean_f1": float(np.mean([m["f1"] for m in values])),
        "mean_auc": float(np.mean([m["auc"] for m in values if np.isfinite(m["auc"])]))
        if any(np.isfinite(m["auc"]) for m in values) else float("nan"),
    }


def compute_best_score(label_metrics: Dict, target_metrics: Dict[str, Dict[str, float]], cfg: CFG) -> float:
    disease_names = ["二尖瓣有病", "主动脉有病", "二尖瓣和主动脉同时有病"]
    disease_macro = float(np.mean([target_metrics[name]["f1"] for name in disease_names]))
    components = [
        (float(cfg.BEST_W_MACRO_F1), disease_macro),
        (float(cfg.BEST_W_MITRAL_F1), target_metrics["二尖瓣有病"]["f1"]),
        (float(cfg.BEST_W_AORTIC_F1), target_metrics["主动脉有病"]["f1"]),
        (float(cfg.BEST_W_MIXED_F1), target_metrics["二尖瓣和主动脉同时有病"]["f1"]),
    ]
    weight_sum = sum(w for w, _ in components if w > 0)
    if weight_sum <= 0:
        return disease_macro
    return float(sum(w * v for w, v in components) / weight_sum)


def compute_pos_weight(samples: List[PatientSample], cfg: CFG) -> torch.Tensor:
    if not samples:
        raise ValueError("compute_pos_weight 收到空样本列表")
    if cfg.CLASS_WEIGHT_MODE == "manual":
        values = np.asarray(cfg.MANUAL_POS_WEIGHT, dtype=np.float32)
        if values.shape != (2,) or np.any(values <= 0):
            raise ValueError(f"MANUAL_POS_WEIGHT 必须是两个正数，当前={values.tolist()}")
        return torch.tensor(values, dtype=torch.float32)

    labels = np.asarray([s.y for s in samples], dtype=np.float32)
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    values = neg / np.clip(pos, 1.0, None)
    return torch.tensor(values.astype(np.float32), dtype=torch.float32)


def compute_class_weight(samples: List[PatientSample], num_classes: int, cfg: Optional[CFG] = None) -> torch.Tensor:
    if int(num_classes) != 2:
        raise ValueError(f"多标签任务 num_classes 必须为 2，当前={num_classes}")
    return compute_pos_weight(samples, cfg or CFG())


def compute_sample_weights(
    samples: List[PatientSample],
    num_classes: int,
    cfg: Optional[CFG] = None,
    power: float = 1.0,
) -> np.ndarray:
    if int(num_classes) != 2:
        raise ValueError(f"多标签任务 num_classes 必须为 2，当前={num_classes}")
    if not samples:
        return np.asarray([], dtype=np.float32)
    cfg = cfg or CFG()
    combo = np.asarray([int(s.y[0]) + 2 * int(s.y[1]) for s in samples], dtype=np.int64)
    if cfg.SAMPLER_WEIGHT_MODE == "manual":
        combo_weight = np.asarray(cfg.MANUAL_SAMPLER_WEIGHT, dtype=np.float32)
        if combo_weight.shape != (4,) or np.any(combo_weight <= 0):
            raise ValueError(f"MANUAL_SAMPLER_WEIGHT 必须是四个正数，当前={combo_weight.tolist()}")
    else:
        counts = np.bincount(combo, minlength=4).astype(np.float32)
        combo_weight = counts.sum() / np.clip(4.0 * counts, 1e-6, None)
        combo_weight = np.power(combo_weight, float(power))
        combo_weight /= np.clip(combo_weight.mean(), 1e-6, None)
    return combo_weight[combo].astype(np.float32)


class MultiLabelBCELoss(nn.Module):
    def __init__(
        self,
        pos_weight: Optional[torch.Tensor] = None,
        gamma: float = 0.0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        if pos_weight is not None:
            self.register_buffer("pos_weight", pos_weight.detach().clone().float())
        else:
            self.pos_weight = None
        self.gamma = max(0.0, float(gamma))
        self.label_smoothing = min(max(float(label_smoothing), 0.0), 0.499)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        target = target.float()
        if logits.shape != target.shape:
            raise ValueError(f"logits 与 target 形状不一致：{logits.shape} vs {target.shape}")
        smooth_target = target * (1.0 - self.label_smoothing) + 0.5 * self.label_smoothing
        bce = F.binary_cross_entropy_with_logits(
            logits,
            smooth_target,
            pos_weight=self.pos_weight,
            reduction="none",
        )
        if self.gamma <= 0:
            return bce.mean()
        prob = torch.sigmoid(logits)
        pt = prob * target + (1.0 - prob) * (1.0 - target)
        focal_factor = torch.pow(torch.clamp(1.0 - pt, min=0.0, max=1.0), self.gamma)
        return (focal_factor * bce).mean()


# =========================
# 7) Reporting and plots
# =========================
def _wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def safe_to_csv(df: "pd.DataFrame", path: str, index: bool = False) -> None:
    safe_mkdir(os.path.dirname(path) or ".")
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="invalid value encountered in cast", category=RuntimeWarning)
        df.to_csv(path, index=index, encoding="utf-8-sig", na_rep="")


def label_metrics_to_table(metrics: Dict[str, Dict[str, float]]) -> "pd.DataFrame":
    rows = []
    for name in CLASS_NAMES:
        m = metrics[name]
        rows.append({
            "标签": name,
            "acc_阳性样本": m["acc"],
            "one_vs_rest_acc": m["acc_ref_ovr"],
            "precision": m["prec"],
            "recall": m["rec"],
            "f1": m["f1"],
            "auc": m["auc"],
            "support": m["support"],
            "pred_count": m["pred_count"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "n": m["n"],
        })
    return pd.DataFrame(rows)


def target_metrics_to_table(metrics: Dict[str, Dict[str, float]]) -> "pd.DataFrame":
    rows = []
    for name in VALVE_TARGET_NAMES:
        m = metrics[name]
        rec_lo, rec_hi = _wilson_ci(int(m["tp"]), int(m["support"]))
        ppv_lo, ppv_hi = _wilson_ci(int(m["tp"]), int(m["pred_count"]))
        rows.append({
            "评估类别": name,
            "acc_阳性样本": m["acc"],
            "one_vs_rest_acc": m["acc_ref_ovr"],
            "precision": m["prec"],
            "precision_95ci_low": ppv_lo,
            "precision_95ci_high": ppv_hi,
            "recall": m["rec"],
            "recall_95ci_low": rec_lo,
            "recall_95ci_high": rec_hi,
            "f1": m["f1"],
            "auc": m["auc"],
            "support": m["support"],
            "pred_count": m["pred_count"],
            "tp": m["tp"], "fp": m["fp"], "fn": m["fn"], "tn": m["tn"], "n": m["n"],
        })
    mean_m = compute_multilabel_mean_metrics(metrics)
    rows.append({
        "评估类别": "mean",
        "precision": mean_m["mean_prec"],
        "recall": mean_m["mean_rec"],
        "f1": mean_m["mean_f1"],
        "auc": mean_m["mean_auc"],
    })
    return pd.DataFrame(rows)


def overall_metrics_to_table(metrics: Dict[str, float]) -> "pd.DataFrame":
    explanations = {
        "subset_accuracy": "两个标签同时预测正确的样本比例",
        "exact_match_accuracy": "与 subset_accuracy 相同",
        "hamming_accuracy": "所有标签位中预测正确的比例",
        "micro_precision": "两个标签合并后的 Micro Precision",
        "micro_recall": "两个标签合并后的 Micro Recall",
        "micro_f1": "两个标签合并后的 Micro F1",
        "macro_precision": "两个标签 Precision 的平均值",
        "macro_recall": "两个标签 Recall 的平均值",
        "macro_f1": "两个标签 F1 的平均值",
        "macro_auc": "两个标签 AUC 的平均值",
    }
    rows = []
    for key, value in metrics.items():
        rows.append({"指标": key, "值": value, "说明": explanations.get(key, "")})
    return pd.DataFrame(rows)


def combination_metrics_to_table(metrics: Dict) -> "pd.DataFrame":
    rows = []
    for i, name in enumerate(COMBINATION_NAMES):
        rows.append({
            "标签组合": name,
            "precision": float(metrics["prec"][i]),
            "recall": float(metrics["rec"][i]),
            "f1": float(metrics["f1"][i]),
            "support": int(metrics["support"][i]),
            "pred_count": int(metrics["pred_count"][i]),
        })
    rows.append({
        "标签组合": "macro_avg",
        "precision": metrics["macro_prec"],
        "recall": metrics["macro_rec"],
        "f1": metrics["macro_f1"],
        "support": metrics["n"],
        "pred_count": metrics["n"],
    })
    rows.append({
        "标签组合": "overall_accuracy",
        "precision": np.nan,
        "recall": np.nan,
        "f1": metrics["overall_acc"],
        "support": metrics["n"],
        "pred_count": metrics["n"],
    })
    return pd.DataFrame(rows)


def build_valve_summary_row(prefix: str, metrics: Dict[str, Dict[str, float]]) -> Dict[str, float]:
    mean_m = compute_multilabel_mean_metrics(metrics)
    row = {
        f"{prefix}_mean_precision": mean_m["mean_prec"],
        f"{prefix}_mean_recall": mean_m["mean_rec"],
        f"{prefix}_mean_f1": mean_m["mean_f1"],
        f"{prefix}_mean_auc": mean_m["mean_auc"],
    }
    for name in VALVE_TARGET_NAMES:
        m = metrics[name]
        for key in ["acc", "acc_ref_ovr", "prec", "rec", "f1", "auc", "support", "pred_count", "tp", "fp", "fn", "tn"]:
            row[f"{prefix}_{key}_{name}"] = m[key]
    return row


def _light_blue_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(
        "light_blue_cm",
        ["#f7fbff", "#deebf7", "#c6dbef", "#9ecae1", "#6baed6"],
    )


def _save_heatmap_matrix(
    mat: np.ndarray,
    out_path: str,
    xlabels: List[str],
    ylabels: List[str],
    title: str,
    normalized: bool = False,
) -> None:
    if plt is None:
        return
    mat = np.asarray(mat)
    fig, ax = plt.subplots(figsize=(7.8, 6.6), dpi=180)
    im = ax.imshow(mat, cmap=_light_blue_cmap(), interpolation="nearest", vmin=0)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(np.arange(len(xlabels)))
    ax.set_yticks(np.arange(len(ylabels)))
    ax.set_xticklabels(xlabels, rotation=25, ha="right")
    ax.set_yticklabels(ylabels)
    vmax = float(np.nanmax(mat)) if mat.size else 0.0
    threshold = vmax * 0.62
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            value = float(mat[i, j])
            label = f"{value:.1f}%" if normalized else str(int(round(value)))
            ax.text(j, i, label, ha="center", va="center", color="white" if value > threshold else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_target_confusion_artifacts(metrics: Dict[str, Dict[str, float]], out_prefix: str) -> None:
    rows = []
    norm_rows = []
    for name in VALVE_TARGET_NAMES:
        m = metrics[name]
        cm = np.asarray([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], dtype=np.int32)
        row_sum = cm.sum(axis=1, keepdims=True)
        norm = cm.astype(np.float32) / np.clip(row_sum, 1, None) * 100.0
        rows.append({"评估类别": name, "TN": m["tn"], "FP": m["fp"], "FN": m["fn"], "TP": m["tp"]})
        norm_rows.append({"评估类别": name, "TNR_%": norm[0, 0], "FPR_%": norm[0, 1], "FNR_%": norm[1, 0], "TPR_%": norm[1, 1]})
        if plt is not None:
            safe_name = {
                "无病(0,0)": "normal",
                "二尖瓣有病": "mitral",
                "主动脉有病": "aortic",
                "二尖瓣和主动脉同时有病": "mixed",
            }[name]
            title = {
                "无病(0,0)": "Normal",
                "二尖瓣有病": "Mitral disease",
                "主动脉有病": "Aortic disease",
                "二尖瓣和主动脉同时有病": "Mitral+Aortic disease",
            }[name]
            _save_heatmap_matrix(cm, f"{out_prefix}_{safe_name}.png", ["Pred negative", "Pred positive"], ["True negative", "True positive"], title)
            _save_heatmap_matrix(norm, f"{out_prefix}_{safe_name}_normalized.png", ["Pred negative", "Pred positive"], ["True negative", "True positive"], title + " (row-normalized)", normalized=True)
    safe_to_csv(pd.DataFrame(rows), out_prefix + ".csv")
    safe_to_csv(pd.DataFrame(norm_rows), out_prefix + "_normalized.csv")


def save_combination_confusion_artifacts(cm: np.ndarray, out_prefix: str) -> None:
    cm = np.asarray(cm, dtype=np.int32)
    safe_to_csv(pd.DataFrame(cm, index=COMBINATION_NAMES, columns=COMBINATION_NAMES), out_prefix + ".csv", index=True)
    norm = cm.astype(np.float32) / np.clip(cm.sum(axis=1, keepdims=True), 1, None) * 100.0
    safe_to_csv(pd.DataFrame(norm, index=COMBINATION_NAMES, columns=COMBINATION_NAMES), out_prefix + "_normalized.csv", index=True)
    if plt is not None:
        _save_heatmap_matrix(cm, out_prefix + ".png", PLOT_TARGET_NAMES, PLOT_TARGET_NAMES, "Label-combination confusion matrix")
        _save_heatmap_matrix(norm, out_prefix + "_normalized.png", PLOT_TARGET_NAMES, PLOT_TARGET_NAMES, "Label-combination confusion matrix (row-normalized)", normalized=True)


def save_metric_bar(metrics: Dict[str, Dict[str, float]], out_png: str) -> None:
    if plt is None:
        return
    x = np.arange(4)
    width = 0.24
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=180)
    for offset, key, label in [(-1, "prec", "Precision"), (0, "rec", "Recall"), (1, "f1", "F1")]:
        values = [metrics[name][key] for name in VALVE_TARGET_NAMES]
        ax.bar(x + offset * width, values, width, label=label)
    ax.set_xticks(x)
    ax.set_xticklabels(PLOT_TARGET_NAMES, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Multi-label target metrics")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def save_true_pred_count_bar(metrics: Dict[str, Dict[str, float]], out_png: str) -> None:
    if plt is None:
        return
    support = np.asarray([metrics[name]["support"] for name in VALVE_TARGET_NAMES], dtype=float)
    pred_count = np.asarray([metrics[name]["pred_count"] for name in VALVE_TARGET_NAMES], dtype=float)
    x = np.arange(4)
    width = 0.38
    fig, ax = plt.subplots(figsize=(10, 5.8), dpi=180)
    ax.bar(x - width / 2, support, width, label="True count")
    ax.bar(x + width / 2, pred_count, width, label="Predicted count")
    ax.set_xticks(x)
    ax.set_xticklabels(PLOT_TARGET_NAMES, rotation=20, ha="right")
    ax.set_ylabel("Count")
    ax.set_title("True count vs predicted count")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def save_metric_artifacts(prefix: str, label_metrics: Dict, target_metrics: Dict[str, Dict[str, float]]) -> None:
    safe_to_csv(label_metrics_to_table(label_metrics), prefix + "_label_metrics.csv")
    safe_to_csv(target_metrics_to_table(target_metrics), prefix + "_multilabel_metrics.csv")
    save_target_confusion_artifacts(target_metrics, prefix + "_target_confusion_matrices")
    save_metric_bar(target_metrics, prefix + "_multilabel_metric_bar.png")
    save_true_pred_count_bar(target_metrics, prefix + "_true_vs_pred_count_bar.png")


def save_training_history_visualizations(history_rows: List[Dict], out_dir: str, title_prefix: str = "") -> None:
    if plt is None or not history_rows:
        return
    df = pd.DataFrame(history_rows)
    plots = [
        (["train_loss", "val_loss"], "train_history_loss_curve.png", "Loss", "Loss"),
        (["multilabel_mean_f1", "score"], "train_history_f1_score_curve.png", "F1 / score", "Score"),
        (["lr"], "train_history_lr_curve.png", "Learning rate", "Learning rate"),
    ]
    for columns, filename, title, ylabel in plots:
        fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=180)
        for column in columns:
            if column in df.columns:
                ax.plot(df["epoch"], pd.to_numeric(df[column], errors="coerce"), linewidth=1.8, label=column)
        ax.set_title((title_prefix + " " + title).strip())
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(loc="best")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, filename), bbox_inches="tight")
        plt.close(fig)


# =========================
# 8) Train / eval
# =========================
class WarmupCosineScheduler:
    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int, total_epochs: int, min_lr_ratio: float = 0.05):
        self.optimizer = optimizer
        self.warmup_epochs = max(1, int(warmup_epochs))
        self.total_epochs = max(self.warmup_epochs + 1, int(total_epochs))
        self.min_lr_ratio = float(min_lr_ratio)
        self.base_lrs = [pg["lr"] for pg in optimizer.param_groups]

    def step(self, epoch: int) -> None:
        current = epoch + 1
        if current <= self.warmup_epochs:
            scale = current / float(self.warmup_epochs)
        else:
            progress = (current - self.warmup_epochs) / float(max(1, self.total_epochs - self.warmup_epochs))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            scale = self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * scale

    def get_last_lr(self) -> List[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]


def build_model(cfg: CFG) -> nn.Module:
    return DynamicGNNPatientHead(cfg)


def build_optimizer(model: nn.Module, cfg: CFG) -> torch.optim.Optimizer:
    backbone_params, head_params = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (backbone_params if name.startswith("image_encoder.") else head_params).append(parameter)
    groups = []
    if backbone_params:
        groups.append({"params": backbone_params, "lr": cfg.LR * cfg.BACKBONE_LR_SCALE})
    if head_params:
        groups.append({"params": head_params, "lr": cfg.LR})
    if not groups:
        raise RuntimeError("模型没有可训练参数")
    use_fused = bool(cfg.TRY_FUSED_ADAMW and torch.cuda.is_available())
    try:
        return torch.optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY, fused=use_fused)
    except TypeError:
        return torch.optim.AdamW(groups, weight_decay=cfg.WEIGHT_DECAY)


def _has_working_triton() -> bool:
    try:
        import triton  # noqa: F401
        return True
    except Exception:
        return False


def optimize_model_for_gpu(model: nn.Module, cfg: CFG, device: torch.device) -> nn.Module:
    if device.type != "cuda":
        return model
    if cfg.USE_CHANNELS_LAST:
        model = model.to(memory_format=torch.channels_last)
    can_compile = bool(
        cfg.COMPILE_MODEL
        and hasattr(torch, "compile")
        and _has_working_triton()
        and not sys.platform.startswith("win")
    )
    if can_compile:
        model = torch.compile(model, mode=cfg.COMPILE_MODE)
        print(f"[GPU] torch.compile=True | mode={cfg.COMPILE_MODE}")
    else:
        print("[GPU] torch.compile=False（当前平台或配置不启用）")
    return model


def is_cuda_oom_error(exc: Exception) -> bool:
    return "out of memory" in str(exc).lower()


@torch.no_grad()
def evaluate(model, loader, device, loss_fn, cfg: CFG, amp_dtype) -> Dict:
    model.eval()
    losses, all_prob, all_true = [], [], []
    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        target = batch["label"].to(device, non_blocking=True)
        if cfg.AMP and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                logits = model(images, mask)
                loss = loss_fn(logits, target)
        else:
            logits = model(images, mask)
            loss = loss_fn(logits, target)
        losses.append(float(loss.item()))
        all_prob.append(torch.sigmoid(logits).detach().float().cpu())
        all_true.append(target.detach().float().cpu())
    if not all_prob:
        raise RuntimeError("验证 DataLoader 为空")
    prob = torch.cat(all_prob, dim=0).numpy().astype(np.float32)
    true = torch.cat(all_true, dim=0).numpy().astype(np.int32)
    return {"val_loss": float(np.mean(losses)), "prob": prob, "true": true}


def train_one_fold(
    cfg: CFG,
    fold_idx: int,
    train_s: List[PatientSample],
    val_s: List[PatientSample],
    label_cols: List[str],
    device: torch.device,
    amp_dtype,
    fold_dir: str,
) -> Dict:
    del label_cols
    safe_mkdir(fold_dir)
    train_ds = CWTImageOnlyDataset(train_s, cfg, train=True)
    val_ds = CWTImageOnlyDataset(val_s, cfg, train=False)

    drop_last = bool(cfg.TRAIN_DROP_LAST and len(train_ds) >= cfg.BATCH_SIZE)
    loader_kwargs = _dataloader_kwargs(cfg)
    if cfg.USE_WEIGHTED_SAMPLER:
        sample_weights = compute_sample_weights(train_s, cfg.NUM_LABELS, cfg, cfg.SAMPLER_POWER)
        sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), len(sample_weights), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, sampler=sampler, shuffle=False,
            collate_fn=train_ds.collate_fn, drop_last=drop_last, **loader_kwargs,
        )
        print(f"[FOLD {fold_idx}] [SAMPLER] enabled=True | mode={cfg.SAMPLER_WEIGHT_MODE}")
    else:
        train_loader = DataLoader(
            train_ds, batch_size=cfg.BATCH_SIZE, shuffle=True,
            collate_fn=train_ds.collate_fn, drop_last=drop_last, **loader_kwargs,
        )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.EVAL_BATCH_SIZE, shuffle=False,
        collate_fn=val_ds.collate_fn, **loader_kwargs,
    )

    model = optimize_model_for_gpu(build_model(cfg).to(device), cfg, device)
    pos_weight = compute_pos_weight(train_s, cfg).to(device) if cfg.USE_CLASS_WEIGHT else None
    gamma = cfg.FOCAL_GAMMA if cfg.USE_FOCAL_LOSS else 0.0
    loss_fn = MultiLabelBCELoss(pos_weight=pos_weight, gamma=gamma, label_smoothing=cfg.LABEL_SMOOTHING)
    print(f"[FOLD {fold_idx}] [LOSS] type={'FocalBCEWithLogits' if cfg.USE_FOCAL_LOSS else 'BCEWithLogits'}")
    print(f"[FOLD {fold_idx}] [LOSS] pos_weight={None if pos_weight is None else pos_weight.detach().cpu().numpy().round(3).tolist()}")

    optimizer = build_optimizer(model, cfg)
    scheduler = WarmupCosineScheduler(optimizer, cfg.WARMUP_EPOCHS, cfg.EPOCHS)
    scaler = torch.amp.GradScaler("cuda", enabled=(cfg.AMP and device.type == "cuda" and amp_dtype == torch.float16))

    best_epoch, best_score, best_val_loss = 0, -float("inf"), float("inf")
    best_label_metrics = best_target_metrics = best_raw = None
    history_rows, no_improve = [], 0
    model_path = os.path.join(fold_dir, "best_model_state_dict.pt")

    for epoch in range(cfg.EPOCHS):
        model.train()
        scheduler.step(epoch)
        start = time.time()
        batch_losses = []
        for batch in train_loader:
            images = batch["images"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if cfg.AMP and device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    logits = model(images, mask)
                    loss = loss_fn(logits, target)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(images, mask)
                loss = loss_fn(logits, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
            batch_losses.append(float(loss.item()))
        if not batch_losses:
            raise RuntimeError("训练 DataLoader 为空；请减小 batch_size 或关闭 TRAIN_DROP_LAST")

        raw = evaluate(model, val_loader, device, loss_fn, cfg, amp_dtype)
        label_metrics = compute_label_metrics_np(raw["prob"], raw["true"])
        target_metrics = compute_target_metrics_np(raw["prob"], raw["true"])
        mean_metrics = compute_multilabel_mean_metrics(target_metrics)
        score = compute_best_score(label_metrics, target_metrics, cfg)
        train_loss = float(np.mean(batch_losses))
        lr = max(scheduler.get_last_lr())
        history_rows.append({
            "epoch": epoch + 1, "lr": lr, "train_loss": train_loss,
            "val_loss": raw["val_loss"], "multilabel_mean_f1": mean_metrics["mean_f1"], "score": score,
        })

        if score > best_score + 1e-8:
            best_epoch, best_score, best_val_loss = epoch + 1, score, raw["val_loss"]
            best_label_metrics = label_metrics
            best_target_metrics = target_metrics
            best_raw = {"prob": raw["prob"].copy(), "true": raw["true"].copy()}
            torch.save(model.state_dict(), model_path)
            no_improve = 0
        else:
            no_improve += 1

        pred_counts = {name: int(m["pred_count"]) for name, m in target_metrics.items()}
        supports = {name: int(m["support"]) for name, m in target_metrics.items()}
        print(
            f"[Fold {fold_idx}][Ep {epoch + 1:03d}] lr={lr:.6f} | train_loss={train_loss:.4f} | "
            f"val_loss={raw['val_loss']:.4f} | multilabel_mean_f1={mean_metrics['mean_f1']:.4f} | "
            f"score={score:.4f} | best={best_score:.4f} | time={format_seconds(time.time() - start)}"
        )
        print(f"    [VAL][pred_count] {pred_counts}")
        print(f"    [VAL][support] {supports}")
        for name in VALVE_TARGET_NAMES:
            m = target_metrics[name]
            auc_text = "NA" if not np.isfinite(m["auc"]) else f"{m['auc']:.4f}"
            print(
                f"    [TARGET][{name}] acc={m['acc']:.4f} | prec={m['prec']:.4f} | rec={m['rec']:.4f} | "
                f"f1={m['f1']:.4f} | auc={auc_text} | support={m['support']} | pred={m['pred_count']} | "
                f"tp={m['tp']} | fp={m['fp']} | fn={m['fn']} | tn={m['tn']}"
            )

        if epoch + 1 >= cfg.MIN_EPOCHS_BEFORE_STOP and no_improve >= cfg.EARLY_STOP_PATIENCE:
            print(f"[Fold {fold_idx}] early stop at epoch={epoch + 1}, best_epoch={best_epoch}")
            break

    if best_label_metrics is None or best_target_metrics is None or best_raw is None:
        raise RuntimeError("训练结束但没有获得最佳验证结果")

    safe_to_csv(pd.DataFrame(history_rows), os.path.join(fold_dir, "train_history.csv"))
    dump_json(history_rows, os.path.join(fold_dir, "train_history.json"), round_ndigits=6)
    save_training_history_visualizations(history_rows, fold_dir, f"Fold {fold_idx}")

    summary_row = {
        "fold": fold_idx,
        "batch_size": cfg.BATCH_SIZE,
        "eval_batch_size": cfg.EVAL_BATCH_SIZE,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_score": best_score,
    }
    summary_row.update(build_valve_summary_row("val", best_target_metrics))
    safe_to_csv(pd.DataFrame([summary_row]), os.path.join(fold_dir, "fold_summary.csv"))
    dump_json(summary_row, os.path.join(fold_dir, "fold_summary.json"), round_ndigits=6)
    save_metric_artifacts(os.path.join(fold_dir, "val"), best_label_metrics, best_target_metrics)

    prob = np.asarray(best_raw["prob"], dtype=np.float32)
    true = np.asarray(best_raw["true"], dtype=np.int32)
    pred = (prob >= 0.5).astype(np.int32)
    patients = [s.patient for s in val_s]
    rows = []
    for i in range(prob.shape[0]):
        rows.append({
            "fold": fold_idx,
            "patient": patients[i] if i < len(patients) else f"sample_{i}",
            "true_mitral": int(true[i, 0]), "true_aortic": int(true[i, 1]),
            "pred_mitral": int(pred[i, 0]), "pred_aortic": int(pred[i, 1]),
            "exact_match": int(np.all(pred[i] == true[i])),
            "prob_mitral": float(prob[i, 0]), "prob_aortic": float(prob[i, 1]),
            "prob_normal": float((1.0 - prob[i, 0]) * (1.0 - prob[i, 1])),
            "prob_mixed": float(prob[i, 0] * prob[i, 1]),
        })
    safe_to_csv(pd.DataFrame(rows), os.path.join(fold_dir, "val_predictions_prob.csv"))

    return {
        "fold": fold_idx,
        "used_batch_size": cfg.BATCH_SIZE,
        "used_eval_batch_size": cfg.EVAL_BATCH_SIZE,
        "fold_dir": fold_dir,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_score": best_score,
        "label_metrics": best_label_metrics,
        "val_metrics": best_label_metrics,  # 兼容旧字段名
        "target_metrics": best_target_metrics,
        "valve_metrics": best_target_metrics,  # 兼容旧字段名
        "summary_row": summary_row,
        "model_path": model_path,
        "best_prob": prob,
        "best_true": true,
        "patients": patients,
    }


def train_one_fold_auto_bs(
    cfg: CFG,
    fold_idx: int,
    train_s: List[PatientSample],
    val_s: List[PatientSample],
    label_cols: List[str],
    device: torch.device,
    amp_dtype,
    fold_dir: str,
) -> Dict:
    if device.type != "cuda" or not cfg.AUTO_BATCH_SIZE:
        return train_one_fold(cfg, fold_idx, train_s, val_s, label_cols, device, amp_dtype, fold_dir)
    candidates = []
    for value in list(cfg.BATCH_SIZE_CANDIDATES) + [cfg.BATCH_SIZE]:
        if int(value) not in candidates:
            candidates.append(int(value))
    for batch_size in candidates:
        trial_cfg = replace(cfg, BATCH_SIZE=batch_size, EVAL_BATCH_SIZE=max(batch_size, min(16, batch_size * 2)))
        try:
            print(f"[GPU][AUTO_BS] fold={fold_idx} try batch_size={trial_cfg.BATCH_SIZE} eval_batch_size={trial_cfg.EVAL_BATCH_SIZE}")
            return train_one_fold(trial_cfg, fold_idx, train_s, val_s, label_cols, device, amp_dtype, fold_dir)
        except RuntimeError as exc:
            if not is_cuda_oom_error(exc):
                raise
            print(f"[GPU][AUTO_BS] batch_size={batch_size} 显存不足，自动尝试更小批量")
            torch.cuda.empty_cache()
    raise RuntimeError(f"所有 batch_size 候选均显存不足：{candidates}")


def aggregate_fold_results(fold_results: List[Dict]) -> Dict:
    if not fold_results:
        raise RuntimeError("没有可聚合的折结果")
    probs = [np.asarray(result["best_prob"], dtype=np.float32) for result in fold_results]
    trues = [np.asarray(result["best_true"], dtype=np.int32) for result in fold_results]
    if any(p.ndim != 2 or p.shape[1] != 2 for p in probs):
        raise ValueError("某折 best_prob 不是 [N,2]")
    if any(t.ndim != 2 or t.shape[1] != 2 for t in trues):
        raise ValueError("某折 best_true 不是 [N,2]")
    prob = np.concatenate(probs, axis=0)
    true = np.concatenate(trues, axis=0)
    label_metrics = compute_label_metrics_np(prob, true)
    target_metrics = compute_target_metrics_np(prob, true)
    overall_metrics = compute_multilabel_overall_metrics(prob, true)
    combination_cm = compute_combination_confusion_matrix(prob, true)
    combination_metrics = compute_combination_metrics_from_cm(combination_cm)
    return {
        "n_folds": len(fold_results),
        "n_samples": int(true.shape[0]),
        "best_val_score_mean": float(np.mean([r["best_val_score"] for r in fold_results])),
        "best_val_score_std": float(np.std([r["best_val_score"] for r in fold_results], ddof=1)) if len(fold_results) > 1 else 0.0,
        "overall_metrics": overall_metrics,
        "label_metrics": label_metrics,
        "target_metrics": target_metrics,
        "combination_cm": combination_cm,
        "combination_metrics": combination_metrics,
        "prob": prob,
        "true": true,
    }


def print_table(title: str, df: "pd.DataFrame", ndigits: int = 4) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    show = df.copy()
    for column in show.columns:
        if pd.api.types.is_float_dtype(show[column]):
            show[column] = show[column].round(ndigits)
    print(show.to_string(index=False))


def _json_summary_from_aggregate(aggregate: Dict) -> Dict:
    return {
        "n_folds": aggregate["n_folds"],
        "n_samples": aggregate["n_samples"],
        "best_val_score_mean": aggregate["best_val_score_mean"],
        "best_val_score_std": aggregate["best_val_score_std"],
        "overall_metrics": aggregate["overall_metrics"],
        "label_metrics": aggregate["label_metrics"],
        "target_metrics": aggregate["target_metrics"],
        "combination_cm": aggregate["combination_cm"],
        "combination_metrics": {
            key: value for key, value in aggregate["combination_metrics"].items() if key != "cm"
        },
    }


def run_self_test() -> None:
    import tempfile
    print("[SELF-TEST] start")
    true = np.asarray([[0,0],[1,0],[0,1],[1,1],[0,0],[1,0],[0,1],[1,1]], dtype=np.int32)
    prob = np.asarray([[.1,.1],[.9,.2],[.2,.8],[.9,.9],[.2,.3],[.8,.4],[.4,.7],[.7,.8]], dtype=np.float32)
    label_metrics = compute_label_metrics_np(prob, true)
    target_metrics = compute_target_metrics_np(prob, true)
    overall = compute_multilabel_overall_metrics(prob, true)
    assert overall["subset_accuracy"] == 1.0
    assert all(np.isfinite(m["auc"]) for m in target_metrics.values())
    cm = compute_combination_confusion_matrix(prob, true)
    assert cm.shape == (4,4) and int(cm.sum()) == len(true)

    logits = torch.randn(8, 2, requires_grad=True)
    target = torch.tensor(true, dtype=torch.float32)
    loss = MultiLabelBCELoss(torch.tensor([1.0, 1.2]), gamma=1.5, label_smoothing=0.05)(logits, target)
    loss.backward()
    assert torch.isfinite(loss)

    graph = DynamicGraphAttention(dim=32, heads=4, drop=0.1, topk=3, temperature=1.0)
    x = torch.randn(2, 5, 32)
    mask = torch.tensor([[1,1,1,1,1],[1,1,0,1,0]], dtype=torch.float32)
    y, adj = graph(x, mask)
    assert y.shape == x.shape and adj.shape == (2,5,5)
    assert torch.isfinite(y).all() and torch.isfinite(adj).all()

    fake_samples = [PatientSample(str(i), {}, row.tolist()) for i, row in enumerate(true)]
    weights = compute_sample_weights(fake_samples, 2, CFG())
    assert weights.shape == (8,) and np.isfinite(weights).all()

    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, "test")
        save_metric_artifacts(prefix, label_metrics, target_metrics)
        save_combination_confusion_artifacts(cm, prefix + "_combination_cm")
        required = [
            prefix + "_label_metrics.csv",
            prefix + "_multilabel_metrics.csv",
            prefix + "_target_confusion_matrices.csv",
            prefix + "_true_vs_pred_count_bar.png" if plt is not None else prefix + "_label_metrics.csv",
        ]
        assert all(os.path.exists(path) for path in required)

    fake_results = []
    for fold, idx in enumerate([slice(0,4), slice(4,8)], 1):
        fold_prob, fold_true = prob[idx], true[idx]
        fake_results.append({
            "fold": fold,
            "best_prob": fold_prob,
            "best_true": fold_true,
            "best_val_score": 1.0,
        })
    aggregate = aggregate_fold_results(fake_results)
    assert aggregate["n_samples"] == 8
    print("[SELF-TEST] passed")


def main() -> None:
    if "--self-test" in sys.argv:
        run_self_test()
        return

    cfg = CFG()
    safe_mkdir(cfg.OUT_DIR)
    seed_everything(cfg.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = pick_autocast_dtype(cfg)

    if device.type == "cuda" and cfg.TF32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print("[DEV]", device, "AMP=", cfg.AMP, "dtype=", amp_dtype)
    print("[PATH] DATA_ROOT =", cfg.DATA_ROOT)
    print("[PATH] LABEL_XLSX=", cfg.LABEL_XLSX)
    print("[PATH] OUT_DIR   =", cfg.OUT_DIR)
    print(
        f"[TUNE] model=DynamicGNN+Swin | task=multilabel | folds={cfg.N_FOLDS} | "
        f"drop={cfg.DROP_RATE:.2f} | node_drop={cfg.NODE_DROPOUT_P:.2f} | "
        f"weighted_sampler={cfg.USE_WEIGHTED_SAMPLER} | focal={cfg.USE_FOCAL_LOSS} | "
        f"label_smoothing={cfg.LABEL_SMOOTHING:.2f}"
    )

    samples, label_cols = scan_dataset(cfg)
    folds = build_kfold_splits(samples, cfg.N_FOLDS, cfg.SEED)
    split_info = {
        "mode": "five_fold_cross_validation_only",
        "n_folds": cfg.N_FOLDS,
        "total_samples": len(samples),
        "label_counts": {
            "二尖瓣病变": int(sum(int(s.y[0]) for s in samples)),
            "主动脉瓣病变": int(sum(int(s.y[1]) for s in samples)),
        },
        "combination_counts": {
            name: int(sum(_combination_index(np.asarray([s.y], dtype=np.int32))[0] == i for s in samples))
            for i, name in enumerate(COMBINATION_NAMES)
        },
        "folds": [
            {"fold": fd["fold"], "train_count": len(fd["train_samples"]), "val_count": len(fd["val_samples"]), "val_patients": fd["val_patients"]}
            for fd in folds
        ],
    }
    dump_json(split_info, os.path.join(cfg.OUT_DIR, "split_info.json"), round_ndigits=6)

    print("\n" + "=" * 80)
    print(f"[5-FOLD CV] total={len(samples)} | folds={cfg.N_FOLDS}")
    print("=" * 80)

    fold_results = []
    for fold_data in folds:
        fold_idx = fold_data["fold"]
        fold_dir = os.path.join(cfg.OUT_DIR, f"fold_{fold_idx}")
        print("\n" + "-" * 80)
        print(f"[FOLD {fold_idx}] train={len(fold_data['train_samples'])} | val={len(fold_data['val_samples'])}")
        print("-" * 80)
        fold_results.append(train_one_fold_auto_bs(
            cfg, fold_idx, fold_data["train_samples"], fold_data["val_samples"],
            label_cols, device, amp_dtype, fold_dir,
        ))

    aggregate = aggregate_fold_results(fold_results)
    safe_to_csv(pd.DataFrame([r["summary_row"] for r in fold_results]), os.path.join(cfg.OUT_DIR, "cv_fold_summary.csv"))
    dump_json(_json_summary_from_aggregate(aggregate), os.path.join(cfg.OUT_DIR, "cv_aggregate_metrics.json"), round_ndigits=6)

    overall_table = overall_metrics_to_table(aggregate["overall_metrics"])
    label_table = label_metrics_to_table(aggregate["label_metrics"])
    target_table = target_metrics_to_table(aggregate["target_metrics"])
    combination_table = combination_metrics_to_table(aggregate["combination_metrics"])

    safe_to_csv(overall_table, os.path.join(cfg.OUT_DIR, "cv_final_overall_metrics.csv"))
    safe_to_csv(label_table, os.path.join(cfg.OUT_DIR, "cv_final_label_metrics.csv"))
    safe_to_csv(target_table, os.path.join(cfg.OUT_DIR, "cv_final_multilabel_targets.csv"))
    safe_to_csv(combination_table, os.path.join(cfg.OUT_DIR, "cv_final_label_combination_metrics.csv"))
    save_metric_artifacts(os.path.join(cfg.OUT_DIR, "cv_total"), aggregate["label_metrics"], aggregate["target_metrics"])
    save_combination_confusion_artifacts(aggregate["combination_cm"], os.path.join(cfg.OUT_DIR, "cv_label_combination_confusion_matrix"))

    pred = (aggregate["prob"] >= 0.5).astype(np.int32)
    rows, offset = [], 0
    for result in fold_results:
        n = result["best_prob"].shape[0]
        for i in range(n):
            p = aggregate["prob"][offset + i]
            t = aggregate["true"][offset + i]
            q = pred[offset + i]
            rows.append({
                "fold": result["fold"],
                "patient": result["patients"][i] if i < len(result["patients"]) else f"sample_{i}",
                "true_mitral": int(t[0]), "true_aortic": int(t[1]),
                "pred_mitral": int(q[0]), "pred_aortic": int(q[1]),
                "exact_match": int(np.all(q == t)),
                "prob_mitral": float(p[0]), "prob_aortic": float(p[1]),
                "prob_normal": float((1.0 - p[0]) * (1.0 - p[1])),
                "prob_mixed": float(p[0] * p[1]),
            })
        offset += n
    safe_to_csv(pd.DataFrame(rows), os.path.join(cfg.OUT_DIR, "cv_all_predictions_prob.csv"))

    if generate_main8_paper_figures is not None:
        try:
            generate_main8_paper_figures(cfg.OUT_DIR, class_names=COMBINATION_NAMES, target_names=VALVE_TARGET_NAMES)
        except Exception as exc:
            print(f"[INFO] 可选论文图工具未执行：{exc}")

    print_table("[CV] 多标签总体指标", overall_table)
    print_table("[CV] 两个疾病标签指标", label_table)
    print_table("[CV] 四个临床目标指标", target_table)
    print_table("[CV] 标签组合分析指标", combination_table)
    print("=" * 80)
    print("Done. Five-fold multi-label cross-validation outputs saved.")


if __name__ == "__main__":
    main()
