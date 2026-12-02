"""Перевірка формату набору даних YOLO-seg (екран "Дані")."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import yaml

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_yaml(root: Path) -> Path | None:
    for p in sorted(root.rglob("*.yaml")):
        try:
            d = yaml.safe_load(p.read_text())
            if isinstance(d, dict) and "names" in d:
                return p
        except Exception:
            pass
    return None


def check_dataset(root: Path, max_errors: int = 30) -> dict:
    root = Path(root)
    rep = {"ok": False, "errors": [], "warnings": [], "splits": {}, "class_counts": Counter(), "names": None, "yaml": None}
    y = find_yaml(root)
    if y is None:
        rep["errors"].append("Не знайдено файл data.yaml з полем names.")
        return rep
    rep["yaml"] = str(y.relative_to(root))
    d = yaml.safe_load(y.read_text())
    names = d["names"]
    names = list(names.values()) if isinstance(names, dict) else list(names)
    rep["names"] = names
    nc = len(names)
    base = y.parent
    for split in ("train", "val", "test"):
        rel = d.get(split)
        if not rel:
            if split != "test":
                rep["errors"].append(f'У data.yaml немає шляху для "{split}".')
            continue
        img_dir = (base / rel) if not Path(rel).is_absolute() else Path(rel)
        if not img_dir.exists():
            rep["errors"].append(f'Папка "{rel}" для "{split}" не існує.')
            continue
        lbl_dir = Path(str(img_dir).replace("/images", "/labels", 1))
        imgs = [p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT]
        n_lbl = n_missing = n_inst = n_bad = 0
        for p in imgs:
            lp = lbl_dir / p.relative_to(img_dir).with_suffix(".txt")
            if not lp.exists():
                n_missing += 1
                continue
            n_lbl += 1
            for i, line in enumerate(lp.read_text().splitlines(), 1):
                parts = line.split()
                if not parts:
                    continue
                err = None
                try:
                    c = int(parts[0]); xs = [float(v) for v in parts[1:]]
                    if not 0 <= c < nc:
                        err = f"клас {c} поза межами 0-{nc - 1}"
                    elif len(xs) < 6 or len(xs) % 2:
                        err = f"полігон має {len(xs)} координат (потрібно парне число ≥ 6)"
                    elif any(v < 0 or v > 1 for v in xs):
                        err = "координати не нормалізовані до [0; 1]"
                    else:
                        rep["class_counts"][(split, names[c])] += 1; n_inst += 1
                except ValueError:
                    err = "нечислові значення"
                if err:
                    n_bad += 1
                    if len(rep["errors"]) < max_errors:
                        rep["errors"].append(f"{split}/{lp.name}, рядок {i}: {err}")
        if n_missing:
            rep["warnings"].append(f"{split}: {n_missing} зображень без файлу розмітки (вважатимуться фоном).")
        rep["splits"][split] = {"зображень": len(imgs), "з розміткою": n_lbl, "екземплярів": n_inst, "помилкових рядків": n_bad}
    rep["ok"] = not rep["errors"] and bool(rep["splits"])
    return rep
