"""Генерація конфігурації навчання Ultralytics (екран "Налаштування")."""
from __future__ import annotations

import json

MODELS = {"YOLOv8n": "yolov8n-seg.pt", "YOLO11n": "yolo11n-seg.pt", "YOLO26n": "yolo26n-seg.pt"}


def run_name(model: str, freeze: int) -> str:
    return f"{MODELS[model].split('-')[0]}_freeze{freeze}"


def train_kwargs(cfg: dict) -> dict:
    return {
        "data": cfg["data"], "epochs": cfg["epochs"], "patience": cfg["patience"], "batch": cfg["batch"],
        "imgsz": cfg["imgsz"], "lr0": cfg["lr0"], "optimizer": cfg["optimizer"], "freeze": cfg["freeze"],
        "seed": cfg["seed"], "project": cfg["project"], "name": run_name(cfg["model"], cfg["freeze"]),
    }


def python_cell(cfg: dict) -> str:
    kw = train_kwargs(cfg)
    body = ",\n".join(f"    {k}={json.dumps(v)}" for k, v in kw.items())
    return (f'from ultralytics import YOLO\n\nmodel = YOLO("{MODELS[cfg["model"]]}")\n'
            f"model.train(\n{body},\n)\n")


def cli_command(cfg: dict) -> str:
    kw = train_kwargs(cfg)
    return "yolo segment train model={} ".format(MODELS[cfg["model"]]) + " ".join(f"{k}={v}" for k, v in kw.items())


def notebook(cfg: dict) -> str:
    def code(src):
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
    cells = [
        code("!pip -q install -U ultralytics"),
        code("from google.colab import drive\ndrive.mount('/content/drive')"),
        code(python_cell(cfg)),
        code("!mkdir -p /content/drive/MyDrive/runs && cp -r /content/runs /content/drive/MyDrive/"),
    ]
    nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
          "nbformat": 4, "nbformat_minor": 0}
    return json.dumps(nb, ensure_ascii=False, indent=1)
