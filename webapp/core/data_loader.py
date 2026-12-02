"""Завантаження запусків навчання Ultralytics (results.csv + args.yaml) і таблиць модуля аналізу.

Працює з будь-якою папкою: рекурсивно шукає підпапки, де є results.csv.
Нічого не вигадує: якщо показник відсутній у файлах, він повертається як None/NaN.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

MASK_MAP = "metrics/mAP50-95(M)"
BOX_MAP = "metrics/mAP50-95(B)"

CLASS_UA = {
    "back_bumper": "задній бампер", "back_door": "задні двері", "back_glass": "заднє скло",
    "back_left_door": "задні ліві двері", "back_left_light": "задній лівий ліхтар", "back_light": "задній ліхтар",
    "back_right_door": "задні праві двері", "back_right_light": "задній правий ліхтар", "front_bumper": "передній бампер",
    "front_door": "передні двері", "front_glass": "лобове скло", "front_left_door": "передні ліві двері",
    "front_left_light": "передня ліва фара", "front_light": "передня фара", "front_right_door": "передні праві двері",
    "front_right_light": "передня права фара", "hood": "капот", "left_mirror": "ліве дзеркало", "object": "object",
    "right_mirror": "праве дзеркало", "tailgate": "задній борт", "trunk": "кришка багажника", "wheel": "колесо",
    "background": "фон",
}


def ua(c: str) -> str:
    return CLASS_UA.get(c, c)


def pretty_model(model_field: str | None, run_name: str = "") -> str:
    """'yolo26n-seg.pt' -> 'YOLO26n'."""
    s = (model_field or run_name or "").lower()
    m = re.search(r"yolo(v?\d+)([nslmx])", s)
    if not m:
        return Path(str(model_field or run_name)).stem
    ver, size = m.groups()
    return f"YOLO{ver.upper() if ver.startswith('v') else ver}{size}".replace("YOLOV", "YOLOv")


@dataclass
class Run:
    name: str
    path: Path
    df: pd.DataFrame
    args: dict = field(default_factory=dict)

    # --- параметри запуску ---
    @property
    def model(self) -> str:
        return pretty_model(self.args.get("model"), self.name)

    @property
    def freeze(self):
        f = self.args.get("freeze")
        if f is None:
            m = re.search(r"freeze[_-]?(\d+)", self.name)
            return int(m.group(1)) if m else None
        return f

    @property
    def label(self) -> str:
        return f"{self.model} f{self.freeze}" if self.freeze is not None else self.name

    @property
    def metric_col(self) -> str:
        return MASK_MAP if MASK_MAP in self.df.columns else BOX_MAP

    # --- підсумки за results.csv ---
    @property
    def epochs_cfg(self):
        return self.args.get("epochs")

    @property
    def patience(self):
        return self.args.get("patience")

    @property
    def epochs_run(self) -> int:
        return int(self.df["epoch"].max())

    @property
    def best_idx(self) -> int:
        return int(self.df[self.metric_col].idxmax())

    @property
    def best_epoch(self) -> int:
        return int(self.df.loc[self.best_idx, "epoch"])

    @property
    def best_value(self) -> float:
        return float(self.df.loc[self.best_idx, self.metric_col])

    @property
    def early_stopped(self) -> bool | None:
        if self.epochs_cfg is None or self.patience is None:
            return None
        return self.epochs_run < int(self.epochs_cfg) and (self.epochs_run - self.best_epoch) >= int(self.patience)

    @property
    def train_time_min(self):
        return float(self.df["time"].iloc[-1]) / 60 if "time" in self.df else None

    @property
    def sec_per_epoch_median(self):
        if "time" not in self.df:
            return None
        t = self.df["time"].to_numpy(dtype=float)
        return float(np.median(np.diff(np.concatenate([[0.0], t]))))

    def summary(self) -> dict:
        r = self.df.loc[self.best_idx]
        g = lambda c: float(r[c]) if c in r else np.nan
        return {
            "Запуск": self.label, "Модель": self.model, "freeze": self.freeze,
            "Епох задано": self.epochs_cfg, "patience": self.patience, "Епох виконано": self.epochs_run,
            "Найкраща епоха": self.best_epoch, "Рання зупинка": self.early_stopped,
            "val mAP50-95(M)": g("metrics/mAP50-95(M)"), "val mAP50(M)": g("metrics/mAP50(M)"),
            "val mAP50-95(B)": g("metrics/mAP50-95(B)"), "val P(M)": g("metrics/precision(M)"),
            "val R(M)": g("metrics/recall(M)"),
            "Час навчання, хв": self.train_time_min, "Медіана, с/епоху": self.sec_per_epoch_median,
            "_name": self.name,
        }


def _read_args(p: Path) -> dict:
    try:
        return yaml.safe_load(p.read_text()) or {}
    except Exception:
        return {}


def find_runs(root: Path) -> list[Run]:
    runs = []
    for csv in sorted(Path(root).rglob("results.csv")):
        try:
            df = pd.read_csv(csv)
            df.columns = [c.strip() for c in df.columns]
            if "epoch" not in df.columns or len(df) == 0:
                continue
        except Exception:
            continue
        d = csv.parent
        args = _read_args(d / "args.yaml") if (d / "args.yaml").exists() else {}
        runs.append(Run(name=args.get("name") or d.name, path=d, df=df.reset_index(drop=True), args=args))
    # однакові імена (дублікати копій) - лишаємо перший
    seen, out = set(), []
    for r in runs:
        if r.name not in seen:
            seen.add(r.name); out.append(r)
    fam_order = {"YOLOv8n": 0, "YOLO11n": 1, "YOLO26n": 2}
    out.sort(key=lambda r: (fam_order.get(r.model, 9), r.model, r.freeze if isinstance(r.freeze, int) else 99, r.name))
    return out


def find_table(root: Path, filename: str) -> pd.DataFrame | None:
    hits = sorted(Path(root).rglob(filename))
    if not hits:
        return None
    try:
        return pd.read_csv(hits[0])
    except Exception:
        return None


def find_cm(root: Path, run_name: str) -> pd.DataFrame | None:
    hits = sorted(Path(root).rglob(f"06_cm_{run_name}.csv"))
    return pd.read_csv(hits[0], index_col=0) if hits else None


def find_weights(run: Run) -> Path | None:
    """weights/best.pt у папці запуску; інакше - у додатковій папці CARPARTSEG_WEIGHTS_DIR (<run>/weights/best.pt)."""
    import os
    p = run.path / "weights" / "best.pt"
    if p.exists():
        return p
    extra = os.environ.get("CARPARTSEG_WEIGHTS_DIR")
    if extra:
        for q in sorted(Path(extra).rglob(f"{run.name}/weights/best.pt")):
            return q
    return None


def extract_zip(data: bytes, dest: Path) -> Path:
    import io
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        for m in z.infolist():
            target = (dest / m.filename).resolve()
            if not str(target).startswith(str(dest.resolve())):
                continue  # захист від zip-slip
            z.extract(m, dest)
    return dest
