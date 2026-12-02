LR_PAIRS = [
    ("back_left_door", "back_right_door"),
    ("back_left_light", "back_right_light"),
    ("front_left_door", "front_right_door"),
    ("front_left_light", "front_right_light"),
    ("left_mirror", "right_mirror"),
]
GENERIC = {
    "front_door": ["front_left_door", "front_right_door"],
    "back_door": ["back_left_door", "back_right_door"],
    "front_light": ["front_left_light", "front_right_light"],
    "back_light": ["back_left_light", "back_right_light"],
}

def cm_pair_rows(cm, m):
    rows = []
    for a, b in LR_PAIRS:
        for true_c, other in [(a, b), (b, a)]:
            t, o = NAME2ID[true_c], NAME2ID[other]
            n_gt = cm[:, t].sum()
            gen = [g for g, subs in GENERIC.items() if true_c in subs]
            gsum = sum(cm[NAME2ID[g], t] for g in gen)
            rows.append({
                "model": m, "true": true_c, "n_gt": int(n_gt),
                "correct": int(cm[t, t]),
                "swapped_LR": int(cm[o, t]),
                "as_generic": int(gsum),
                "missed(background)": int(cm[NC, t]),
                "other": int(
                    n_gt - cm[t, t] - cm[o, t] - gsum - cm[NC, t]
                ),
                "correct_rate": cm[t, t] / n_gt,
                "swap_rate": cm[o, t] / n_gt,
                "correct_side_rate": (
                    cm[t, t] / max(cm[t, t] + cm[o, t], 1)
                ),
            })
    return rows

lr_df = pd.DataFrame([
    r for m in MODEL_NAMES for r in cm_pair_rows(CMS[m], m)
])
lr_tot = lr_df.groupby("model")[
    ["n_gt", "correct", "swapped_LR", "as_generic",
     "missed(background)", "other"]
].sum().loc[MODEL_NAMES]
lr_tot["correct_side_rate"] = (
    lr_tot.correct / (lr_tot.correct + lr_tot.swapped_LR)
)
lr_tot["swap_rate"] = lr_tot.swapped_LR / lr_tot.n_gt
