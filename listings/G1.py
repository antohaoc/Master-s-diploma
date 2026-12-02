METRICS = [
    "P(B)", "R(B)", "F1(B)", "mAP50(B)", "mAP50-95(B)",
    "P(M)", "R(M)", "F1(M)", "mAP50(M)", "mAP50-95(M)",
]
MEAN_EXCL = f"mean_excl_{'+'.join(EXCLUDE_CLASSES) or 'none'}"

def wide(split, metric, with_mean=True):
    d = metrics_df[(metrics_df.split == split)]
    w = d.pivot_table(index="class", columns="model", values=metric)
    w = w[[m for m in MODEL_NAMES if m in w.columns]]
    order = [NAMES[c] for c in range(NC) if NAMES[c] in w.index]
    out = w.loc[order]
    if with_mean:
        keep_rows = [c for c in order if c in KEEP]
        out.loc[MEAN_EXCL] = out.loc[keep_rows].mean()
        out.loc["all (Ultralytics, 23 кл.)"] = w.loc["all"]
    return out

def delta_table(split, metric, with_mean=True):
    w = wide(split, metric, with_mean)
    out = {}
    for fam, n in PAIRS:
        out[f"{fam}: f{n}-f0"] = (
            w[f"{fam}_freeze{n}"] - w[f"{fam}_freeze0"]
        )
    out["YOLO26n-YOLO11n (f0)"] = (
        w["yolo26n_freeze0"] - w["yolo11n_freeze0"]
    )
    return pd.DataFrame(out)

sp_rows = []
for met in ["mAP50-95(M)", "mAP50-95(B)"]:
    d = delta_table("test", met, with_mean=False).loc[KEEP]
    for col in d.columns[:-1]:
        for base, cnts in [
            ("test", TEST_COUNTS), ("train", TRAIN_COUNTS)
        ]:
            rho, pv = spearmanr(
                cnts.reindex(d.index).values, d[col].values
            )
            sp_rows.append({
                "metric": met, "pair": col, "counts": base,
                "n_classes": len(d), "spearman_rho": rho, "p_value": pv,
            })
sp_df = pd.DataFrame(sp_rows)
