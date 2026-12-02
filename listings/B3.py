FIGURES = {
    "MaskP_curve.png": "fig_P_3x3.png",
    "MaskR_curve.png": "fig_R_3x3.png",
    "MaskPR_curve.png": "fig_PR_3x3.png",
    "confusion_matrix_normalized.png": "fig_CM_3x3.png",
}
SOURCE_NAMES = {0: "test", 1: "test_cm", 2: "val", 3: "plain"}

def _split_source_folder(name: str):
    # ключ запуску і пріоритет джерела; менший пріоритет кращий
    if name.endswith("_test_cm"):
        return name[: -len("_test_cm")], 1
    if name.endswith("_test"):
        return name[: -len("_test")], 0
    if name.endswith("_val"):
        return name[: -len("_val")], 2
    return name, 3
def discover_runs(root: Path):
    # усі папки-джерела кожного запуску за пріоритетом
    grouped = {}
    for folder in root.iterdir():
        if not folder.is_dir():
            continue
        key, prio = _split_source_folder(folder.name)
        grouped.setdefault(key, []).append((prio, folder))
    runs = []
    for key, items in grouped.items():
        items.sort(key=lambda t: t[0])
        model, freeze = _parse_run_name(key)
        runs.append({
            "key": key,
            "folders": items,
            "folder": items[0][1],
            "source": SOURCE_NAMES[items[0][0]],
            "model": model,
            "freeze": freeze,
        })
    return runs
def resolve_file(run, filename: str):
    # перша за пріоритетом папка, де файл справді є
    for prio, folder in run["folders"]:
        path = folder / filename
        if path.exists():
            return path, SOURCE_NAMES[prio]
    return None, None
def compose_grid(runs, filename, out_name, best_key):
    models = sorted({r["model"] for r in runs}, key=model_sort_key)
    freezes = sorted({r["freeze"] for r in runs}, key=freeze_sort_key)
    by_cell = {(r["model"], r["freeze"]): r for r in runs}
    n_rows, n_cols = len(models), len(freezes)
    fig, axes = plt.subplots(n_rows, n_cols, squeeze=False)
    for i, model in enumerate(models):
        for j, freeze in enumerate(freezes):
            ax = axes[i, j]
            run = by_cell.get((model, freeze))
            if run is None:
                ax.axis("off")
                continue
            path, src = resolve_file(run, filename)
            if path is None:
                ax.axis("off")
                continue
            ax.imshow(crop_white(Image.open(path)))
            is_best = run["key"] == best_key
            ax.set_title(_panel_title(model, freeze, is_best))
            if is_best:
                _gold_frame(ax)
            else:
                ax.set_axis_off()
    fig.savefig(OUT_DIR / out_name, dpi=300, bbox_inches="tight")
    return OUT_DIR / out_name

runs = discover_runs(ROOT)
best_key, source = pick_best_run(runs)
for filename, out_name in FIGURES.items():
    compose_grid(runs, filename, out_name, best_key)
# ... аналогічно будуються повнорозмірна матриця
# найкращого запуску та матриці запусків із freeze = 0
