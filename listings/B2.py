# Сітка: рядки - моделі, стовпці - значення freeze.
# Найкращий запуск обводиться золотою рамкою.
# discover_runs, load_results - як у лістингу Б.1;
# pretty_model, model_sort_key, freeze_sort_key - підписи й порядок сітки

models = sorted({r["model"] for r in runs}, key=model_sort_key)
freezes = sorted({r["freeze"] for r in runs}, key=freeze_sort_key)
by_cell = {(r["model"], r["freeze"]): r for r in runs}
n_rows, n_cols = len(models), len(freezes)
fig, axes = plt.subplots(
    n_rows, n_cols, sharex=True, sharey=True, squeeze=False,
)

overall = None
for i, model in enumerate(models):
    for j, freeze in enumerate(freezes):
        ax = axes[i, j]
        run = by_cell.get((model, freeze))
        if run is None:
            ax.axis("off")
            continue
        df = load_results(run["folder"])
        epochs = df["epoch"]
        ax.plot(epochs, df["train/seg_loss"], label="навчальна")
        ax.plot(epochs, df["val/seg_loss"], label="валідаційна")
        best = int(df.loc[df["metrics/mAP50-95(M)"].idxmax(), "epoch"])
        last = int(df["epoch"].max())
        best_map = float(df["metrics/mAP50-95(M)"].max())
        early = (
            last - best >= run["patience"] and last < run["max_epochs"]
        )
        ax.axvline(best, ls="--", label="найкраща епоха")
        if early:
            ax.axvline(last, ls=":", label="рання зупинка")
        title = f"{pretty_model(model)}, freeze = {freeze}"
        ax.set_title(title)
        if overall is None or best_map > overall[0]:
            overall = (best_map, ax, run["key"])

best_map, best_ax, best_run = overall
for spine in best_ax.spines.values():
    spine.set_color(GOLD)
    spine.set_linewidth(2.2)
best_ax.set_title(best_ax.get_title() + " - найкраща")
fig.savefig(OUT, dpi=300, bbox_inches="tight")
