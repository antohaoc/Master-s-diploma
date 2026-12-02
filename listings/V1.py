import os, glob, pickle
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd, yaml
import torch
from ultralytics import YOLO
from ultralytics.data.utils import check_det_dataset
from scipy.stats import spearmanr

DEFAULT_ROOTS = [
    "/content/drive/MyDrive/<каталог_запусків>/freeze-carparts",
]
RUNS_ROOTS = (
    os.environ["RUNS_ROOTS"].split(":")
    if os.environ.get("RUNS_ROOTS") else DEFAULT_ROOTS
)
FAMILIES = ["yolov8n", "yolo11n", "yolo26n"]
FREEZES = [0, 6, 10]
MODEL_NAMES = [f"{f}_freeze{n}" for f in FAMILIES for n in FREEZES]
PAIRS = [(f, n) for f in FAMILIES for n in FREEZES[1:]]
DATA = os.environ.get("DATA", "carparts-seg.yaml")
IMGSZ, BATCH = 640, 16
DEVICE = os.environ.get(
    "DEVICE", 0 if torch.cuda.is_available() else "cpu"
)
CONF_VIS, CONF_PRED = 0.25, 0.05
CONF_LIST, IOU_MATCH = [0.10, 0.25, 0.50], 0.5
EXCLUDE_CLASSES = ["object"]
BOOT_B = 10000
RELIABLE_N = 15
OUT = Path(os.environ.get(
    "OUT_DIR", "/content/drive/MyDrive/<каталог_аналізу>"
))
WORK = Path(os.environ.get(
    "WORK_DIR", str(OUT.parent / "analysis_v2_work")
))
WEIGHTS = {}
for m in MODEL_NAMES:
    cands = [
        Path(r) / m / "weights" / "best.pt" for r in RUNS_ROOTS
    ]
    chosen = next((p for p in cands if p.exists()), None)
    if chosen:
        WEIGHTS[m] = chosen
DATA_INFO = check_det_dataset(DATA)
NAMES = {int(k): v for k, v in DATA_INFO["names"].items()}
NC = len(NAMES)
NAME2ID = {v: k for k, v in NAMES.items()}
KEEP = [NAMES[c] for c in range(NC) if NAMES[c] not in EXCLUDE_CLASSES]
