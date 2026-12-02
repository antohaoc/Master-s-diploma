# передбачення на тестових зображеннях
for m, w in WEIGHTS.items():
    model = YOLO(str(w))
    PREDS[m] = {}
    for p in TEST_IMAGES:
        r = model.predict(
            str(p), imgsz=IMGSZ, conf=CONF_PRED,
            device=DEVICE, verbose=False,
        )[0]
        if r.masks is not None:
            polys = r.masks.xy
        else:
            polys = [np.zeros((0, 2), np.float32)] * len(r.boxes)
        PREDS[m][p.name] = {
            "hw": r.orig_shape,
            "cls": r.boxes.cls.cpu().numpy().astype(int),
            "conf": r.boxes.conf.cpu().numpy(),
            "xyxy": r.boxes.xyxy.cpu().numpy(),
            "poly": [np.asarray(q, np.float32) for q in polys],
        }
    del model

COUNTERPART = {}
for a, b in LR_PAIRS:
    COUNTERPART[NAME2ID[a]] = NAME2ID[b]
    COUNTERPART[NAME2ID[b]] = NAME2ID[a]

MAXSIDE = 320

def raster(polys, hw, norm):
    h, w = hw
    s = min(1.0, MAXSIDE / max(h, w))
    H, W = max(1, round(h * s)), max(1, round(w * s))
    out = np.zeros((len(polys), H * W), bool)
    for k, xy in enumerate(polys):
        if len(xy) < 3:
            continue
        scale = np.array([w, h]) if norm else 1
        q = np.round(xy * scale * s).astype(np.int32)
        mk = np.zeros((H, W), np.uint8)
        cv2.fillPoly(mk, [q], 1)
        out[k] = mk.ravel().astype(bool)
    return out

def iou_matrix(A, B):
    if len(A) == 0 or len(B) == 0:
        return np.zeros((len(A), len(B)))
    A = A.astype(np.float32)
    B = B.astype(np.float32)
    inter = A @ B.T
    denom = np.maximum(A.sum(1)[:, None] + B.sum(1)[None] - inter, 1)
    return inter / denom

# покадрове зіставлення на порозі conf = 0.25
# ... аналогічно для інших порогів із CONF_LIST
for m in MODEL_NAMES:
    for p in TEST_IMAGES:
        P = PREDS[m][p.name]
        gt = GT_CACHE[p.name]
        G = raster([xy for _, xy in gt], P["hw"], True)
        gcls = np.array([c for c, _ in gt], int)
        keep = np.where(P["conf"] >= CONF_VIS)[0]
        keep = keep[np.argsort(-P["conf"][keep])]
        pcls = P["cls"][keep]
        Pm = raster([P["poly"][k] for k in keep], P["hw"], False)
        iou = iou_matrix(Pm, G)
        gt_used = np.zeros(len(gcls), bool)
        tp = fp = swaps = 0
        for j in range(len(keep)):
            if len(gcls):
                cand = np.where(
                    (gcls == pcls[j]) & ~gt_used
                    & (iou[j] >= IOU_MATCH)
                )[0]
            else:
                cand = []
            if len(cand):
                g = cand[np.argmax(iou[j, cand])]
                gt_used[g] = True
                tp += 1
            else:
                fp += 1
                if len(gcls):
                    g = int(np.argmax(iou[j]))
                    swapped = (
                        iou[j, g] >= IOU_MATCH
                        and COUNTERPART.get(gcls[g]) == pcls[j]
                    )
                    if swapped:
                        swaps += 1
        fn = int((~gt_used).sum())
