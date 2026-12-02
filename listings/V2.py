def per_class_rows(res, m, split):
    rows = []
    idx = list(map(int, res.box.ap_class_index))
    nt_c = res.nt_per_class
    fam, fr = m.split("_freeze")[0], int(m.split("_freeze")[1])
    for i, c in enumerate(idx):
        r = {
            "split": split, "model": m, "family": fam, "freeze": fr,
            "class_id": c, "class": NAMES[c],
            "instances": int(nt_c[c]),
        }
        for t, mt in [("B", res.box), ("M", res.seg)]:
            r[f"P({t})"] = float(mt.p[i])
            r[f"R({t})"] = float(mt.r[i])
            r[f"F1({t})"] = float(mt.f1[i])
            r[f"mAP50({t})"] = float(mt.ap50[i])
            r[f"mAP50-95({t})"] = float(mt.ap[i])
        rows.append(r)
    r = {
        "split": split, "model": m, "family": fam, "freeze": fr,
        "class_id": -1, "class": "all",
        "instances": int(nt_c.sum()),
    }
    for t, mt in [("B", res.box), ("M", res.seg)]:
        p, rec, ap50, ap = map(float, mt.mean_results())
        r[f"P({t})"], r[f"R({t})"] = p, rec
        r[f"mAP50({t})"], r[f"mAP50-95({t})"] = ap50, ap
        r[f"F1({t})"] = float(np.mean(mt.f1))
    rows.append(r)
    return rows

metric_rows, CMS = [], {}
for m, w in WEIGHTS.items():
    model = YOLO(str(w))
    for split in ["test", "val"]:
        res = model.val(data=DATA, split=split, imgsz=IMGSZ,
                        batch=BATCH, device=DEVICE, plots=False,
                        verbose=False, project=str(WORK / "val_runs"),
                        name=f"{m}_{split}", exist_ok=True)
        metric_rows += per_class_rows(res, m, split)
    # матриця помилок на conf = 0.25, mAP не використовується
    res_cm = model.val(data=DATA, split="test", imgsz=IMGSZ,
                       batch=BATCH, device=DEVICE, conf=CONF_VIS,
                       plots=True, verbose=False,
                       project=str(WORK / "val_runs"),
                       name=f"{m}_test_cm", exist_ok=True)
    CMS[m] = np.array(res_cm.confusion_matrix.matrix)
    del model
metrics_df = pd.DataFrame(metric_rows)
