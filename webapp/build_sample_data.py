"""Копіює runs, таблиці аналізу і приклади зображень у sample_data/.

Джерела задаються змінними середовища (локальні копії запусків, таблиць і набору Carparts-Seg):

  CARPARTSEG_RUNS_DIR      каталог freeze-carparts з підпапками запусків
  CARPARTSEG_TABLES_DIR    каталог таблиць модуля аналізу
  CARPARTSEG_TEST_IMAGES   каталог тестових зображень (екран 5)
  CARPARTSEG_DATASET       корінь набору (images/, labels/, carparts-seg.yaml)
"""
import os
import shutil
import sys
from pathlib import Path

import yaml


def need(env: str) -> Path:
    raw = os.environ.get(env)
    if not raw:
        sys.exit(f"Задайте змінну середовища {env}")
    path = Path(raw)
    if not path.exists():
        sys.exit(f"{env} не існує: {path}")
    return path


RUNS = need("CARPARTSEG_RUNS_DIR")
TABLES = need("CARPARTSEG_TABLES_DIR")
TEST_IMG = need("CARPARTSEG_TEST_IMAGES")
SRC = need("CARPARTSEG_DATASET")
OUT = Path(__file__).parent / "sample_data"
BEST = "yolo26n_freeze0"

if OUT.exists():
    shutil.rmtree(OUT)
for run in sorted(p for p in RUNS.iterdir() if (p / "results.csv").exists()):
    d = OUT / "runs" / run.name
    d.mkdir(parents=True)
    for f in ["results.csv", "args.yaml", "confusion_matrix_normalized.png"]:
        shutil.copy2(run / f, d / f)
    if run.name == BEST:
        (d / "weights").mkdir()
        shutil.copy2(run / "weights" / "best.pt", d / "weights" / "best.pt")

a = OUT / "analysis"
a.mkdir()
wanted = [
    "00_train_args.csv",
    "01_class_counts_long.csv",
    "02b_overall_test_metrics.csv",
    "03_test_mAP50-95(M).csv",
    "03_test_F1(M).csv",
    "05b_left_right_summary.csv",
    "14_bootstrap_dF1.csv",
    "21b_test_near_duplicates.csv",
] + [f"06_cm_{r.name}.csv" for r in RUNS.iterdir() if r.is_dir()]
for f in wanted:
    if (TABLES / f).exists():
        shutil.copy2(TABLES / f, a / f)

s = OUT / "samples"
s.mkdir()
imgs = sorted(TEST_IMG.glob("*.jpg"))
for i in [0, 40, 120, 200]:
    if i < len(imgs):
        shutil.copy2(imgs[i], s / imgs[i].name)

mini = OUT / "dataset_mini"
yaml_path = SRC / "carparts-seg.yaml"
names = yaml.safe_load(open(yaml_path))["names"]
for split, n in [("train", 6), ("val", 3), ("test", 3)]:
    (mini / "images" / split).mkdir(parents=True, exist_ok=True)
    (mini / "labels" / split).mkdir(parents=True, exist_ok=True)
    for p in sorted((SRC / "images" / split).glob("*.jpg"))[:n]:
        shutil.copy2(p, mini / "images" / split / p.name)
        shutil.copy2(SRC / "labels" / split / (p.stem + ".txt"), mini / "labels" / split / (p.stem + ".txt"))
yaml.safe_dump(
    {"path": ".", "train": "images/train", "val": "images/val", "test": "images/test", "names": names},
    open(mini / "data.yaml", "w"),
    allow_unicode=True,
    sort_keys=False,
)

print("ok", sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6, "MB")
