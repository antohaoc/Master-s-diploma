from pathlib import Path
import re
import pandas as pd
ROOT = Path(
    "/content/drive/MyDrive/<каталог_запусків>/freeze-carparts"
)
TRAIN_ROOT = ROOT
RUN_RE = re.compile(
    r"^(?P<model>.+?)_freeze(?P<freeze>\d+)$"
)
DEFAULT_PATIENCE = 20
DEFAULT_EPOCHS = 100
# pretty_model, model_sort_key, freeze_sort_key - підписи й порядок сітки
def _parse_run_name(name: str):
    match = RUN_RE.match(name)
    if match:
        return match.group("model"), int(match.group("freeze"))
    return name, None
def _read_train_args(folder: Path):
    patience, epochs = DEFAULT_PATIENCE, DEFAULT_EPOCHS
    path = folder / "args.yaml"
    if not path.exists():
        return patience, epochs
    import yaml
    data = yaml.safe_load(path.read_text()) or {}
    if data.get("patience") is not None:
        patience = int(data["patience"])
    if data.get("epochs") is not None:
        epochs = int(data["epochs"])
    return patience, epochs
def discover_runs(root: Path):
    runs = []
    for folder in sorted(root.iterdir(), key=lambda p: p.name.lower()):
        if not folder.is_dir() or not (folder / "results.csv").exists():
            continue
        model, freeze = _parse_run_name(folder.name)
        patience, max_epochs = _read_train_args(folder)
        runs.append({
            "key": folder.name, "folder": folder,
            "model": model, "freeze": freeze,
            "patience": patience, "max_epochs": max_epochs,
        })
    return runs
def load_results(folder: Path) -> pd.DataFrame:
    df = pd.read_csv(folder / "results.csv")
    df.columns = df.columns.str.strip()
    return df
def pick_best_run(runs):
    keys = [r["key"] for r in runs]
    scores = {}
    for key in keys:
        csv_path = TRAIN_ROOT / key / "results.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path)
        df.columns = df.columns.str.strip()
        if "metrics/mAP50-95(M)" not in df.columns:
            continue
        scores[key] = float(df["metrics/mAP50-95(M)"].max())
    if scores:
        best = max(scores, key=scores.get)
        return best, "TRAIN_ROOT results.csv"
    # ... запасний варіант: максимум mAP50-95(M) на тестовій
    # вибірці у файлі 02_per_class_metrics_long.csv, клас all

runs = discover_runs(ROOT)
overall = None
for run in runs:
    df = load_results(run["folder"])
    best = int(df.loc[df["metrics/mAP50-95(M)"].idxmax(), "epoch"])
    last = int(df["epoch"].max())
    best_map = float(df["metrics/mAP50-95(M)"].max())
    early = (
        last - best >= run["patience"] and last < run["max_epochs"]
    )
    if overall is None or best_map > overall[0]:
        overall = (best_map, run["key"])
best_key, source = pick_best_run(runs)
