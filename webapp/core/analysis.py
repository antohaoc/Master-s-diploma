"""Модуль автоматизованого аналізу: вибір найкращої конфігурації та порівняння запусків."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data_loader import Run


def summary_table(runs: list[Run]) -> pd.DataFrame:
    return pd.DataFrame([r.summary() for r in runs])


def best_run(runs: list[Run]) -> Run | None:
    """Найкращий запуск за максимумом валідаційного mAP50-95(M)."""
    return max(runs, key=lambda r: r.best_value) if runs else None


def epoch_time_savings(runs: list[Run]) -> pd.DataFrame:
    """Зміна медіанної тривалості епохи відносно freeze = 0 тієї ж архітектури."""
    rows = []
    by_model: dict[str, dict] = {}
    for r in runs:
        by_model.setdefault(r.model, {})[r.freeze] = r
    for model, d in by_model.items():
        base = d.get(0)
        for f, r in sorted(d.items(), key=lambda x: (x[0] if isinstance(x[0], int) else 99)):
            row = {"Модель": model, "freeze": f, "Медіана, с/епоху": r.sec_per_epoch_median,
                   "Епох виконано": r.epochs_run, "Час навчання, хв": r.train_time_min}
            if base is not None and f != 0 and r.sec_per_epoch_median and base.sec_per_epoch_median:
                # як у таблиці модуля аналізу (00_train_args.csv): медіани округлено до 0,1 с
                rb, r0 = round(r.sec_per_epoch_median, 1), round(base.sec_per_epoch_median, 1)
                row["Скорочення епохи, %"] = 100 * (1 - rb / r0)
                row["Зміна часу навчання, %"] = 100 * (r.train_time_min / base.train_time_min - 1)
            rows.append(row)
    return pd.DataFrame(rows)


def test_metrics_view(df: pd.DataFrame | None, excl: bool = True) -> pd.DataFrame | None:
    if df is None:
        return None
    sfx = "_excl" if excl else ""
    cols = {f"mAP50-95(M){sfx}": "mAP50-95 (маски)", f"mAP50(M){sfx}": "mAP50 (маски)",
            f"macroF1(M){sfx}": "макро-F1 (маски)", f"mAP50-95(B){sfx}": "mAP50-95 (рамки)",
            f"mAP50(B){sfx}": "mAP50 (рамки)"}
    keep = {k: v for k, v in cols.items() if k in df.columns}
    out = df[["model", "family", "freeze", *keep]].rename(columns=keep)
    fam = {"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo26n": "YOLO26n"}
    out["Запуск"] = out["family"].map(lambda x: fam.get(x, x)) + " f" + out["freeze"].astype(str)
    return out


def bootstrap_summary(b: pd.DataFrame | None) -> pd.DataFrame | None:
    if b is None or "pair" not in b.columns:
        return None
    k = ~b["excluded"] if "excluded" in b.columns else pd.Series(True, index=b.index)
    bb = b[k]
    agg = {"Порівнянь": ("class", "count")}
    for col, name in [("significant_ci", "ДІ без нуля"), ("significant_bh", "Значущі (БГ)"), ("significant_holm", "Значущі (Голм)")]:
        if col in bb.columns:
            agg[name] = (col, "sum")
    s = bb.groupby("pair", sort=False).agg(**agg).reset_index().rename(columns={"pair": "Пара"})
    if "significant_holm" in bb.columns:
        s["Із них покращень (Голм)"] = bb.groupby("pair", sort=False).apply(lambda g: int(((g.dF1 > 0) & g.significant_holm).sum())).values
    return s
