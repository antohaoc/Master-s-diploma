def f1_from(cc):
    tp, fp, fn = cc[..., 0], cc[..., 1], cc[..., 2]
    ok = 2 * tp + fp + fn > 0
    return np.where(ok, 2 * tp / np.maximum(2 * tp + fp + fn, 1), np.nan)

def holm(p):
    p = np.asarray(p)
    o = np.argsort(p)
    m_ = len(p)
    adj = np.empty(m_)
    run = 0
    for k, i in enumerate(o):
        run = max(run, (m_ - k) * p[i])
        adj[i] = min(1, run)
    return adj

def bh(p):
    p = np.asarray(p)
    o = np.argsort(p)[::-1]
    m_ = len(p)
    adj = np.empty(m_)
    run = 1
    for k, i in enumerate(o):
        run = min(run, p[i] * m_ / (m_ - k))
        adj[i] = run
    return adj

rng = np.random.default_rng(0)
nimg = len(TEST_IMAGES)
boot_rows, BOOT_DIST = [], {}
Wc = [
    rng.multinomial(nimg, np.full(nimg, 1 / nimg), size=1000)
    for _ in range(BOOT_B // 1000)
]
for fam, n in PAIRS:
    b, m = f"{fam}_freeze0", f"{fam}_freeze{n}"
    cb = cls_counts[(b, CONF_VIS)]
    cm_ = cls_counts[(m, CONF_VIS)]
    d0 = f1_from(cm_.sum(0)) - f1_from(cb.sum(0))
    db = np.concatenate([
        f1_from(np.einsum("bi,ick->bck", W, cm_))
        - f1_from(np.einsum("bi,ick->bck", W, cb))
        for W in Wc
    ])
    BOOT_DIST[(fam, n)] = db.astype(np.float32)
    for c in range(NC):
        x = db[:, c]
        x = x[~np.isnan(x)]
        p = min(1.0, 2 * min(
            ((x <= 0).sum() + 1) / (len(x) + 1),
            ((x >= 0).sum() + 1) / (len(x) + 1),
        )) if len(x) else np.nan
        boot_rows.append({
            "pair": f"{fam}: f{n} vs f0",
            "family": fam, "freeze": n, "class": NAMES[c],
            "n_test": int(TEST_COUNTS.get(NAMES[c], 0)),
            "F1_f0": f1_from(cb.sum(0))[c],
            "F1_fN": f1_from(cm_.sum(0))[c],
            "dF1": d0[c],
            "ci_low": np.percentile(x, 2.5) if len(x) else np.nan,
            "ci_high": np.percentile(x, 97.5) if len(x) else np.nan,
            "p_boot": p,
        })
boot_df = pd.DataFrame(boot_rows)
boot_df["excluded"] = boot_df["class"].isin(EXCLUDE_CLASSES)
k_ = ~boot_df.excluded
boot_df.loc[k_, "p_holm"] = holm(boot_df.loc[k_, "p_boot"].values)
boot_df.loc[k_, "q_bh"] = bh(boot_df.loc[k_, "p_boot"].values)
boot_df["significant_ci"] = (
    (boot_df.ci_low > 0) | (boot_df.ci_high < 0)
)
boot_df["significant_holm"] = boot_df.p_holm < 0.05
boot_df["significant_bh"] = boot_df.q_bh < 0.05
