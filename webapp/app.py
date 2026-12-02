"""CarPartSeg - вебзастосунок сегментації деталей автомобіля.

Запуск:  streamlit run app.py
"""
from __future__ import annotations

import io
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core import analysis as A
from core import config_gen as C
from core.data_loader import (CLASS_UA, extract_zip, find_cm, find_runs, find_table, find_weights, ua)
from core.dataset_check import check_dataset

APP_DIR = Path(__file__).parent
DEFAULT_DATA = Path(os.environ.get("CARPARTSEG_DATA", APP_DIR / "sample_data"))

st.set_page_config(page_title="CarPartSeg", page_icon="🚗", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1400px;}
h1, h2, h3 {letter-spacing: -0.01em;}
.cps-hero {background: linear-gradient(90deg,#1F5EFF 0%,#5B8CFF 100%); color: #fff; border-radius: 14px;
           padding: 16px 22px; margin-bottom: 14px;}
.cps-hero h2 {color:#fff; margin:0; font-size: 1.45rem;}
.cps-hero p {margin:4px 0 0 0; opacity:.92; font-size: .95rem;}
.cps-note {background:#FFF7E6; border:1px solid #8A5A00; border-radius:10px; padding:10px 14px; font-size:.9rem; margin: 6px 0 12px 0;}
.cps-card {background:#fff; border:1px solid #222; border-radius:12px; padding:14px 16px;}
div[data-testid="stMetric"] {background:#fff; border:1px solid #222; border-radius:12px; padding:10px 14px;}
.cps-step {display:inline-block; background:#E8EEFF; color:#1F5EFF; border-radius:999px; padding:2px 10px; font-size:.8rem; font-weight:600;}
section[data-testid="stSidebar"] {background:#fff; border-right:1px solid #222;}
hr, [data-testid="stDivider"] div {border-color:#222 !important; background-color:#222 !important;}
[data-testid="stExpander"], [data-testid="stExpander"] details {
  border: 1px solid #222 !important;
}
[data-testid="stFileUploaderDropzone"] {
  border: 1px solid #222 !important;
}
[data-baseweb="select"] > div,
[data-baseweb="input"] > div,
[data-testid="stNumberInputContainer"],
[data-testid="stNumberInput"] [data-baseweb="input"] > div {
  border-color: #222 !important;
}
[data-testid="stDataFrame"],
[data-testid="stDataFrameResizable"],
[data-testid="stTable"] {
  border: 1px solid #222 !important;
}
[data-testid="stImage"] img {
  border: 1px solid #222 !important;
  border-radius: 8px;
}
[data-testid="stCode"], .stCode, pre {
  border: 1px solid #222 !important;
}
[data-baseweb="tab-border"], [data-baseweb="tab-highlight"] + div,
[data-testid="stTabs"] [role="tablist"] {
  border-bottom-color: #222 !important;
}
[data-testid="stAlert"] {
  border: 1px solid #222 !important;
}
.stAppDeployButton, [data-testid="stAppDeployButton"] {display: none !important;}
[data-testid="stFileUploaderDropzone"] button p,
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p {
  font-size: 0 !important; line-height: 0 !important;
}
[data-testid="stFileUploaderDropzone"] button p::after,
[data-testid="stFileUploaderDropzone"] button [data-testid="stMarkdownContainer"] p::after {
  content: "Завантажити"; font-size: 0.875rem; line-height: 1.5;
}
[data-testid="stFileUploaderDropzoneInstructions"] {font-size: 0 !important;}
[data-testid="stFileUploaderDropzoneInstructions"] * {font-size: 0 !important; color: transparent !important; height: 0;}
[data-testid="stFileUploaderDropzoneInstructions"]::after {
  content: "До 1 ГБ"; font-size: 0.8rem; color: #5c6370;
}
</style>
""", unsafe_allow_html=True)

SCREENS = ["1. Дані", "2. Налаштування", "3. Навчання і статистика", "4. Результати", "5. Використання моделі"]
SPLIT_UA = {"train": "навчання", "val": "валідація", "test": "тест"}
SUMM_UA = {
    "freeze": "Заморожено модулів", "patience": "Епох без покращення",
    "val mAP50-95(M)": "mAP50-95(M), валідація", "val mAP50(M)": "mAP50(M), валідація",
    "val mAP50-95(B)": "mAP50-95(B), валідація", "val P(M)": "P(M), валідація",
    "val R(M)": "R(M), валідація",
}
PALETTE = {"YOLOv8n": "#2E86DE", "YOLO11n": "#10AC84", "YOLO26n": "#EE5253"}
DASH = {0: "solid", 6: "dash", 10: "dot"}


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "-"
    return f"{x:.{nd}f}".replace(".", ",")


def note(text):
    st.markdown(f'<div class="cps-note">{text}</div>', unsafe_allow_html=True)


def hero(step, title, sub):
    st.markdown(f'<div class="cps-hero"><span class="cps-step" style="background:#fff">{step}</span>'
                f'<h2>{title}</h2><p>{sub}</p></div>', unsafe_allow_html=True)


def df_ua(df: pd.DataFrame, nd=3):
    """Числа з комою як десятковим роздільником."""
    out = df.copy()
    for c in out.columns:
        if pd.api.types.is_float_dtype(out[c]):
            out[c] = out[c].map(lambda v: fmt(v, nd))
        elif pd.api.types.is_bool_dtype(out[c]):
            out[c] = out[c].map({True: "так", False: "ні"})
    return out


# ---------------------------------------------------------------- джерело даних
@st.cache_data(show_spinner=False)
def load_all(root: str):
    runs = find_runs(Path(root))
    return runs


with st.sidebar:
    st.markdown("### 🚗 CarPartSeg")
    qp = st.query_params.get("screen")
    idx = int(qp) - 1 if qp and qp.isdigit() and 1 <= int(qp) <= 5 else 0
    screen = st.radio("Екран", SCREENS, index=idx, label_visibility="collapsed")
    st.divider()
    st.markdown("**Джерело запусків**")
    src = st.radio("Джерело", ["Дані дослідження (9 запусків)", "Папка на диску", "Завантажити ZIP"],
                   label_visibility="collapsed")
    root = DEFAULT_DATA
    if src == "Папка на диску":
        p = st.text_input("Шлях до папки з запусками", value=str(DEFAULT_DATA))
        root = Path(p)
    elif src == "Завантажити ZIP":
        up = st.file_uploader("ZIP з папками запусків (results.csv, args.yaml)", type=["zip"])
        if up is not None:
            key = f"zip_{up.name}_{up.size}"
            if key not in st.session_state:
                st.session_state[key] = str(extract_zip(up.getvalue(), Path(tempfile.mkdtemp(prefix="cps_runs_"))))
            root = Path(st.session_state[key])
    runs = load_all(str(root)) if Path(root).exists() else []
    st.caption(f"Знайдено запусків: **{len(runs)}**")
    if not runs:
        st.warning("У вибраній папці немає results.csv.")

RUN_BY = {r.label: r for r in runs}
overall = find_table(root, "02b_overall_test_metrics.csv") if Path(root).exists() else None


def line_style(r):
    return dict(color=PALETTE.get(r.model, "#555"), dash=DASH.get(r.freeze, "solid"), width=2)


# ================================================================ 1. ДАНІ
if screen == SCREENS[0]:
    hero("Екран 1", "Дані", "Завантаження фото з розміткою або вибір готового набору; перевірка формату YOLO-seg.")
    mode = st.segmented_control("Набір даних", ["Готовий набір Carparts-Seg", "Власний набір (ZIP)", "Демонстраційний мінінабір"],
                                default="Готовий набір Carparts-Seg")
    if mode == "Готовий набір Carparts-Seg":
        cc = find_table(root, "01_class_counts_long.csv")
        if cc is None:
            st.info("Таблиця кількості класів (01_class_counts_long.csv) у вибраному джерелі відсутня.")
        else:
            imgs = cc.groupby("split")["images"].max()
            # кількість зображень спліту = кількість файлів; беремо з таблиці dup-перевірки, якщо є
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Класів", cc["class"].nunique())
            for col, split in zip([c2, c3, c4], ["train", "val", "test"]):
                col.metric(f"Екземплярів, {SPLIT_UA.get(split, split)}", f"{int(cc[cc.split == split].instances.sum()):,}".replace(",", " "))
            st.caption("Офіційний поділ Ultralytics Carparts-Seg: 3156 / 401 / 276 зображень (навчання / валідація / тест), разом 3833.")
            piv = cc.pivot_table(index="class", columns="split", values="instances", aggfunc="sum").fillna(0)
            piv = piv[[c for c in ["train", "val", "test"] if c in piv.columns]].sort_values("train")
            fig = go.Figure()
            for s, colr in zip(piv.columns, ["#1F5EFF", "#10AC84", "#F39C12"]):
                fig.add_bar(y=[ua(c) for c in piv.index], x=piv[s], name=SPLIT_UA.get(s, s), orientation="h", marker_color=colr)
            fig.update_layout(barmode="group", height=640, margin=dict(l=10, r=10, t=30, b=10),
                              title="Кількість екземплярів за класами (незбалансований набір)", legend=dict(orientation="h"))
            st.plotly_chart(fig, use_container_width=True)
            near = find_table(root, "21b_test_near_duplicates.csv")
            if near is not None:
                with st.expander("Перевірка перетину вибірок (перцептивні хеші)"):
                    st.dataframe(near, hide_index=True, use_container_width=True)
    else:
        target = None
        if mode == "Власний набір (ZIP)":
            up = st.file_uploader("ZIP у форматі YOLO-seg: data.yaml, images/{train,val,test}, labels/{train,val,test}", type=["zip"])
            if up is not None:
                key = f"ds_{up.name}_{up.size}"
                if key not in st.session_state:
                    st.session_state[key] = str(extract_zip(up.getvalue(), Path(tempfile.mkdtemp(prefix="cps_ds_"))))
                target = Path(st.session_state[key])
        else:
            target = root / "dataset_mini"
            st.caption("12 зображень Carparts-Seg (6 / 3 / 3) з оригінальною розміткою - для демонстрації перевірки.")
        if target is not None and target.exists():
            rep = check_dataset(target)
            if rep["ok"]:
                st.success(f"Формат коректний · {rep['yaml']} · класів: {len(rep['names'])}")
            else:
                st.error("Набір не пройшов перевірку.")
            c = st.columns(len(rep["splits"]) or 1)
            for col, (s, v) in zip(c, rep["splits"].items()):
                col.metric(f"{SPLIT_UA.get(s, s)}: зображень", v["зображень"], help=str(v))
            if rep["splits"]:
                st.dataframe(pd.DataFrame(rep["splits"]).T, use_container_width=True)
            for w in rep["warnings"]:
                st.warning(w)
            for e in rep["errors"]:
                st.error(e)
            if rep["class_counts"]:
                cc = pd.Series(rep["class_counts"]).rename("екземплярів").reset_index()
                cc.columns = ["вибірка", "клас", "екземплярів"]
                cc["клас"] = cc["клас"].map(ua)
                cc["вибірка"] = cc["вибірка"].map(lambda s: SPLIT_UA.get(s, s))
                st.dataframe(cc.pivot_table(index="клас", columns="вибірка", values="екземплярів", fill_value=0),
                             use_container_width=True)
    note("Заплановано: завантаження набору у хмарне сховище наборів даних. "
         "На поточному етапі перевірка формату виконується локально.")

# ================================================================ 2. НАЛАШТУВАННЯ
elif screen == SCREENS[1]:
    hero("Екран 2", "Налаштування", "Модель, рівень заморожування і параметри навчання: готова конфігурація Ultralytics.")
    left, right = st.columns([1, 1.25], gap="large")
    with left:
        st.markdown("#### Модель і заморожування")
        model = st.segmented_control("Модель", list(C.MODELS), default="YOLO26n")
        freeze = st.segmented_control("Заморожування, кількість модулів", [0, 6, 10], default=0,
                                      format_func=lambda f: f"{f} модулів")
        st.markdown("#### Параметри навчання")
        a, b = st.columns(2)
        epochs = a.number_input("Кількість епох", 1, 1000, 100)
        patience = b.number_input("Епох без покращення до ранньої зупинки", 0, 500, 20)
        batch = a.selectbox("Розмір пакета", [4, 8, 16, 32, 64], index=2)
        imgsz = b.selectbox("Розмір зображення", [320, 416, 512, 640, 800, 1024], index=3)
        with st.expander("Додаткові параметри"):
            lr0 = st.number_input("Початкова швидкість навчання", 0.0001, 1.0, 0.01, format="%.4f")
            optimizer = st.selectbox("Оптимізатор", ["AdamW", "SGD", "Adam", "auto"])
            seed = st.number_input("Зерно", 0, 10_000, 0)
            data = st.text_input("Файл набору даних", "carparts-seg.yaml")
            project = st.text_input("Папка проєкту", "runs/freeze-carparts")
    model = model or "YOLO26n"; freeze = 0 if freeze is None else freeze
    cfg = dict(model=model, freeze=freeze, epochs=int(epochs), patience=int(patience), batch=int(batch), imgsz=int(imgsz),
               lr0=float(lr0), optimizer=optimizer, seed=int(seed), data=data, project=project)
    with right:
        st.markdown(f"#### Конфігурація запуску `{C.run_name(model, freeze)}`")
        same = RUN_BY.get(f"{model} f{freeze}")
        if same is not None:
            st.caption("Довідка з реального запуску з такою ж конфігурацією (Google Colab):")
            m1, m2, m3 = st.columns(3)
            m1.metric("Медіана епохи", f"{fmt(same.sec_per_epoch_median, 1)} с")
            m2.metric("Епох до зупинки", same.epochs_run)
            m3.metric("Найкращий mAP50-95(M), валідація", fmt(same.best_value))
        t1, t2, t3 = st.tabs(["Комірка Python (Colab)", "Команда в терміналі", "Параметри"])
        with t1:
            st.code(C.python_cell(cfg), language="python")
        with t2:
            st.code(C.cli_command(cfg), language="bash")
        with t3:
            st.json(C.train_kwargs(cfg))
        d1, d2 = st.columns(2)
        d1.download_button("⬇ Блокнот .ipynb для Colab", C.notebook(cfg), file_name=f"train_{C.run_name(model, freeze)}.ipynb",
                           mime="application/x-ipynb+json", use_container_width=True)
        if d2.button("➕ Додати до черги запусків", use_container_width=True, type="primary"):
            st.session_state.setdefault("queue", []).append({**cfg, "name": C.run_name(model, freeze),
                                                             "added": time.strftime("%H:%M:%S")})
            st.toast("Додано до черги")
        note("Навчання з цього екрана <b>не запускається</b>: формуються конфігурація, комірка і блокнот, які виконуються в Google Colab. "
             "Запуск навчання в хмарі з екрана - запланована інтеграція.")
        q = st.session_state.get("queue", [])
        if q:
            st.markdown("**Локальна черга**")
            qdf = pd.DataFrame(q)[["added", "name", "epochs", "patience", "batch", "imgsz"]].rename(columns={
                "added": "час", "name": "назва", "epochs": "епохи",
                "patience": "епох без покращення", "batch": "пакет", "imgsz": "розмір зображення",
            }).assign(статус="очікує запуску в хмарі")
            st.dataframe(qdf, hide_index=True, use_container_width=True)

# ================================================================ 3. НАВЧАННЯ
elif screen == SCREENS[2]:
    hero("Екран 3", "Навчання і статистика", "Поточна епоха, криві втрат і mAP50-95(M), найкраща епоха, рання зупинка, черга запусків.")
    if not runs:
        st.stop()
    labels = list(RUN_BY)
    default = "YOLO26n f0" if "YOLO26n f0" in RUN_BY else labels[0]
    c1, c2, c3 = st.columns([1.2, 2.5, 1])
    sel = c1.selectbox("Запуск", labels, index=labels.index(default))
    r = RUN_BY[sel]
    n = len(r.df)
    ep = c2.slider("Епоха (відтворення results.csv)", 1, n, st.session_state.get(f"ep_{sel}", n), key=f"slider_{sel}")
    speed = c3.select_slider("Швидкість", [0.02, 0.05, 0.1, 0.2], value=0.05, format_func=lambda s: f"{s:.2f} с/еп")
    play = c3.button("▶ Відтворити", use_container_width=True, type="primary")
    note("Відтворюється реальний журнал results.csv вибраного запуску епоха за епохою. Під'єднання до живого навчання "
         "в хмарі заплановано; дані надходитимуть у тому самому форматі.")
    holder = st.empty()

    loss_cols = [c for c in ["train/box_loss", "train/seg_loss", "train/cls_loss", "val/box_loss", "val/seg_loss", "val/cls_loss"]
                 if c in r.df.columns]

    def render(k):
        d = r.df.iloc[:k]
        cur = d.iloc[-1]
        best_i = int(d[r.metric_col].idxmax())
        with holder.container():
            m = st.columns(5)
            m[0].metric("Поточна епоха", f"{int(cur.epoch)} / {r.epochs_cfg or '-'}")
            m[1].metric("mAP50-95(M), валідація", fmt(cur[r.metric_col]))
            m[2].metric("Найкраща епоха", int(d.loc[best_i, "epoch"]), f"mAP {fmt(d.loc[best_i, r.metric_col])}", delta_color="off")
            m[3].metric("Час від старту", f"{fmt(cur['time'] / 60, 1)} хв" if "time" in d else "-")
            wait = int(cur.epoch - d.loc[best_i, "epoch"])
            stopped = k == n and r.early_stopped
            m[4].metric("Без покращення", f"{wait} / {r.patience}" if r.patience is not None else wait,
                        "рання зупинка" if stopped else ("досягнуто ліміту епох" if k == n else "триває"), delta_color="off")
            g1, g2 = st.columns(2)
            f1 = go.Figure()
            for c in loss_cols:
                f1.add_scatter(x=d.epoch, y=d[c], name=c, mode="lines",
                               line=dict(dash="solid" if c.startswith("train") else "dot", width=2))
            f1.update_layout(title="Втрати (навчання - суцільні, валідація - пунктир)", height=380,
                             margin=dict(l=10, r=10, t=40, b=10), xaxis=dict(title="епоха", range=[1, max(n, 10)]),
                             legend=dict(orientation="h", y=-0.2))
            g1.plotly_chart(f1, use_container_width=True)
            f2 = go.Figure()
            for c, nm in [("metrics/mAP50-95(M)", "mAP50-95(M)"), ("metrics/mAP50(M)", "mAP50(M)"), ("metrics/mAP50-95(B)", "mAP50-95(B)")]:
                if c in d:
                    f2.add_scatter(x=d.epoch, y=d[c], name=nm, mode="lines", line=dict(width=2.5 if "95(M)" in nm else 1.5))
            f2.add_vline(x=int(d.loc[best_i, "epoch"]), line_dash="dash", line_color="#10AC84",
                         annotation_text="найкраща епоха", annotation_position="top left")
            if stopped:
                f2.add_vline(x=int(cur.epoch), line_dash="dot", line_color="#EE5253",
                             annotation_text="рання зупинка", annotation_position="bottom right")
            if r.args.get("close_mosaic") and r.epochs_cfg and k >= r.epochs_cfg - r.args["close_mosaic"]:
                f2.add_vrect(x0=r.epochs_cfg - r.args["close_mosaic"] + 0.5, x1=r.epochs_cfg, fillcolor="#F39C12", opacity=0.08,
                             line_width=0, annotation_text="закриття мозаїки", annotation_position="bottom left")
            f2.update_layout(title="Метрики на валідаційній вибірці", height=380, margin=dict(l=10, r=10, t=40, b=10),
                             xaxis=dict(title="епоха", range=[1, max(n, 10)]), legend=dict(orientation="h", y=-0.2))
            g2.plotly_chart(f2, use_container_width=True)

    if play:
        for k in range(1, n + 1):
            render(k); time.sleep(speed)
    else:
        render(ep)

    st.markdown("#### Черга запусків")
    rows = []
    for x in runs:
        rows.append({"Запуск": x.label, "Статус": "завершено", "Епох": f"{x.epochs_run} / {x.epochs_cfg}",
                     "Найкраща епоха": x.best_epoch, "Рання зупинка": "так" if x.early_stopped else "ні",
                     "mAP50-95(M), валідація": fmt(x.best_value), "Час, хв": fmt(x.train_time_min, 1),
                     "с/епоху (медіана)": fmt(x.sec_per_epoch_median, 1)})
    for q in st.session_state.get("queue", []):
        rows.append({"Запуск": q["name"], "Статус": "у черзі", "Епох": f"0 / {q['epochs']}"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

# ================================================================ 4. РЕЗУЛЬТАТИ
elif screen == SCREENS[3]:
    hero("Екран 4", "Результати", "Модуль автоматизованого аналізу: найкраща конфігурація, зведені криві, таблиці метрик, "
         "матриця помилок і порівняння запусків.")
    if not runs:
        st.stop()
    best = A.best_run(runs)
    summ = A.summary_table(runs)
    tm = A.test_metrics_view(overall, excl=True)
    st.markdown(f"#### 🏆 Найкраща конфігурація: **{best.label}**")
    st.caption("Критерій вибору - максимальний mAP50-95(M) на валідаційній вибірці (results.csv), як у модулі аналізу.")
    k = st.columns(5)
    k[0].metric("mAP50-95(M), валідація", fmt(best.best_value))
    k[1].metric("Найкраща епоха", f"{best.best_epoch} / {best.epochs_run}")
    if tm is not None and (tm["Запуск"] == best.label).any():
        tb = tm[tm["Запуск"] == best.label].iloc[0]
        k[2].metric("mAP50-95 (маски), тест", fmt(tb["mAP50-95 (маски)"]))
        k[3].metric("mAP50 (маски), тест", fmt(tb["mAP50 (маски)"]))
        k[4].metric("макро-F1 (маски), тест", fmt(tb["макро-F1 (маски)"]))
    else:
        for c in k[2:]:
            c.metric("тестові метрики", "немає даних")
    if tm is not None:
        st.caption("Тестові метрики - за 22 класами деталей без класу object (таблиця 02b модуля аналізу).")

    tabs = st.tabs(["Зведені криві", "Таблиці метрик", "Матриця помилок", "Порівняння запусків", "Статистика (бутстреп, Голм)"])
    with tabs[0]:
        metric = st.radio("Показник", ["metrics/mAP50-95(M)", "metrics/mAP50(M)", "metrics/mAP50-95(B)", "val/seg_loss", "train/seg_loss"],
                          horizontal=True, format_func=lambda c: c.split("/")[-1] + (" (валідація)" if c.startswith("metrics") else ""))
        f = go.Figure()
        for r in runs:
            if metric in r.df:
                f.add_scatter(x=r.df.epoch, y=r.df[metric], name=r.label, mode="lines", line=line_style(r))
                if metric.startswith("metrics"):
                    f.add_scatter(x=[r.best_epoch], y=[r.df.loc[r.best_idx, metric]], mode="markers",
                                  marker=dict(color=PALETTE.get(r.model), size=8, symbol="star"), showlegend=False,
                                  hovertext=f"{r.label}: найкраща епоха {r.best_epoch}")
        f.update_layout(height=520, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="епоха", yaxis_title=metric,
                        legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(f, use_container_width=True)
        st.caption("Колір - архітектура; лінія: суцільна f0, штрихова f6, пунктир f10. ★ - найкраща епоха.")
    with tabs[1]:
        st.markdown("**Валідація (results.csv, найкраща епоха кожного запуску)**")
        st.dataframe(df_ua(summ.drop(columns=["_name"]).rename(columns=SUMM_UA), 3), hide_index=True, use_container_width=True)
        if tm is not None:
            excl = st.toggle("Без класу object (22 класи деталей)", value=True)
            tv = A.test_metrics_view(overall, excl=excl)
            st.markdown("**Тестова вибірка, 276 зображень (модуль аналізу)**")
            show = tv.drop(columns=["model", "family", "freeze"]).set_index("Запуск")
            st.dataframe(show.style.format(lambda v: fmt(v)).highlight_max(axis=0, color="#D7F5E8"), use_container_width=True)
        else:
            st.info("Тестові метрики для вибраного джерела відсутні (немає 02b_overall_test_metrics.csv).")
        pc = find_table(root, "03_test_mAP50-95(M).csv")
        if pc is not None:
            with st.expander("mAP50-95(M) за класами на тестовій вибірці"):
                pc = pc.copy(); pc["class"] = pc["class"].map(ua)
                st.dataframe(pc.set_index("class").style.format(lambda v: fmt(v)).background_gradient(cmap="RdYlGn", axis=None),
                             use_container_width=True)
    with tabs[2]:
        c1, c2 = st.columns([1, 3])
        lab = c1.selectbox("Запуск", list(RUN_BY), index=list(RUN_BY).index(best.label))
        rr = RUN_BY[lab]
        kind = c1.radio("Джерело", ["Тест, поріг 0,25 (модуль аналізу)", "Валідація (Ultralytics, PNG)"])
        cm = find_cm(root, rr.name)
        if kind.startswith("Тест") and cm is not None:
            norm = cm.div(cm.sum(axis=0).replace(0, np.nan), axis=1)
            z = norm.to_numpy()
            fig = go.Figure(go.Heatmap(z=z, x=[ua(c) for c in cm.columns], y=[ua(c) for c in cm.index], colorscale="Blues",
                                       zmin=0, zmax=1, text=cm.to_numpy(), hovertemplate="прогноз: %{y}<br>істина: %{x}<br>частка: %{z:.2f}<br>к-сть: %{text}<extra></extra>"))
            fig.update_layout(height=720, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="істинний клас",
                              yaxis_title="прогнозований клас", yaxis_autorange="reversed")
            c2.plotly_chart(fig, use_container_width=True)
            c1.caption("Нормалізовано за стовпцями (істинний клас). Рядки - прогноз, як в Ultralytics.")
        else:
            png = rr.path / "confusion_matrix_normalized.png"
            if png.exists():
                c2.image(str(png), use_container_width=True)
            else:
                c2.info("Матриця помилок для цього запуску відсутня.")
    with tabs[3]:
        if tm is not None:
            metric = st.selectbox("Показник (тест)", ["mAP50-95 (маски)", "mAP50 (маски)", "макро-F1 (маски)", "mAP50-95 (рамки)"])
            piv = tm.pivot_table(index="family", columns="freeze", values=metric)
            piv.index = [{"yolov8n": "YOLOv8n", "yolo11n": "YOLO11n", "yolo26n": "YOLO26n"}.get(i, i) for i in piv.index]
            piv = piv.reindex([i for i in ["YOLOv8n", "YOLO11n", "YOLO26n"] if i in piv.index])
            c1, c2 = st.columns(2)
            h = go.Figure(go.Heatmap(z=piv.values, x=[f"{c} модулів" for c in piv.columns], y=piv.index, colorscale="RdYlGn",
                                     text=[[fmt(v) for v in row] for row in piv.values], texttemplate="%{text}"))
            h.update_layout(title=f"{metric}: модель × заморожування", height=330, margin=dict(l=10, r=10, t=40, b=10))
            c1.plotly_chart(h, use_container_width=True)
            delta = piv.sub(piv[0], axis=0).drop(columns=[0])
            d = go.Figure()
            for f_ in delta.columns:
                d.add_bar(x=delta.index, y=delta[f_], name=f"f{f_} - f0", text=[fmt(v) for v in delta[f_]], textposition="outside")
            d.update_layout(title=f"Зміна {metric} відносно запуску без заморожування", height=330, margin=dict(l=10, r=10, t=40, b=10),
                            barmode="group", yaxis_tickformat=".3f")
            c2.plotly_chart(d, use_container_width=True)
        sv = A.epoch_time_savings(runs)
        st.markdown("**Витрати на навчання**")
        red = sv["Скорочення епохи, %"].dropna() if "Скорочення епохи, %" in sv else pd.Series(dtype=float)
        if len(red):
            st.markdown(f"Заморожування скорочує медіанну тривалість епохи лише на **{fmt(red.min(), 1)}-{fmt(red.max(), 1)} %**; "
                        "загальний час визначається моментом ранньої зупинки.")
        c1, c2 = st.columns([1.3, 1])
        c1.dataframe(df_ua(sv.rename(columns={"freeze": "Заморожено модулів"}), 1), hide_index=True, use_container_width=True)
        b = go.Figure()
        for r in runs:
            b.add_bar(x=[r.label], y=[r.sec_per_epoch_median], marker_color=PALETTE.get(r.model), showlegend=False,
                      text=[fmt(r.sec_per_epoch_median, 1)], textposition="outside")
        b.update_layout(title="Медіанна тривалість епохи, с (Google Colab)", height=330, margin=dict(l=10, r=10, t=40, b=10))
        c2.plotly_chart(b, use_container_width=True)
    with tabs[4]:
        bt = find_table(root, "14_bootstrap_dF1.csv")
        bs = A.bootstrap_summary(bt)
        if bs is None:
            st.info("Результати бутстрепу (14_bootstrap_dF1.csv) у вибраному джерелі відсутні.")
        else:
            st.markdown("Парний бутстреп за тестовими зображеннями, різниця F1 класу (поріг 0,25) fk-f0, "
                        "B = 10 000, 6 пар × 22 класи = 132 порівняння; поправки Голма і Бенджаміні-Гохберга.")
            tot = bs.drop(columns=["Пара"]).sum()
            m = st.columns(4)
            m[0].metric("Порівнянь", int(tot["Порівнянь"]))
            m[1].metric("ДІ не містить нуля", int(tot.get("ДІ без нуля", 0)))
            m[2].metric("Значущі (БГ)", int(tot.get("Значущі (БГ)", 0)))
            m[3].metric("Значущі (Голм)", int(tot.get("Значущі (Голм)", 0)),
                        help=f"Із них покращень: {int(tot.get('Із них покращень (Голм)', 0))}")
            st.caption(f"Із значущих за Голмом змін покращень: {int(tot.get('Із них покращень (Голм)', 0))} - усі є погіршеннями."
                       if int(tot.get('Із них покращень (Голм)', 0)) == 0 else "")
            st.dataframe(bs, hide_index=True, use_container_width=True)
            k_ = ~bt["excluded"] if "excluded" in bt else slice(None)
            sig = bt[k_ & bt["significant_ci"]].copy() if "significant_ci" in bt else bt
            sig = sig.sort_values("dF1")
            fig = go.Figure()
            colors = ["#EE5253" if h else ("#F39C12" if bh else "#8395A7")
                      for h, bh in zip(sig.get("significant_holm", False), sig.get("significant_bh", False))]
            fig.add_scatter(x=sig.dF1, y=[f"{p.split(':')[0].replace('yolo', 'YOLO').replace('YOLOv', 'YOLOv')} {p.split(':')[1].split(' vs')[0].strip()} · {ua(c)}"
                                          for p, c in zip(sig.pair, sig["class"])],
                            error_x=dict(type="data", symmetric=False, array=sig.ci_high - sig.dF1, arrayminus=sig.dF1 - sig.ci_low),
                            mode="markers", marker=dict(color=colors, size=9))
            fig.add_vline(x=0, line_color="#333")
            fig.update_layout(title="ΔF1 з 95 % ДІ (лише порівняння, де ДІ не містить нуля): червоний - значуще за Голмом, "
                              "помаранчевий - лише за БГ", height=max(420, 22 * len(sig)), margin=dict(l=10, r=10, t=50, b=10),
                              xaxis_title="ΔF1")
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Дані: 14_bootstrap_dF1.csv. Оцінки бутстрепу наближені й не враховують мінливості повторного навчання.")

# ================================================================ 5. ВИКОРИСТАННЯ МОДЕЛІ
elif screen == SCREENS[4]:
    hero("Екран 5", "Використання моделі", "Завантаження ваг best.pt, перевірка на нових фото, підключення через програмний інтерфейс.")
    if not runs:
        st.stop()
    best = A.best_run(runs)
    with_w = [r for r in runs if find_weights(r)]
    if not with_w:
        st.warning("У вибраному джерелі немає файлів weights/best.pt.")
        st.stop()
    labels = [r.label for r in with_w]
    default = labels.index(best.label) if best.label in labels else 0
    c1, c2 = st.columns([1, 2.2], gap="large")
    with c1:
        sel = st.selectbox("Модель", labels, index=default, help="Типово - найкраща конфігурація з екрана 4")
        r = RUN_BY[sel]
        w = find_weights(r)
        st.download_button(f"⬇ Завантажити ваги best.pt ({w.stat().st_size / 1e6:.1f} МБ)", w.read_bytes(),
                           file_name=f"{r.name}_best.pt", use_container_width=True, type="primary")
        lr = find_table(root, "05b_left_right_summary.csv")
        if lr is not None and "correct_side_rate" in lr:
            rate = lr.set_index("model")["correct_side_rate"]
            mine = f" Для {r.label}: {fmt(rate.get(r.name, np.nan) * 100, 1)} %." if r.name in rate else ""
            st.warning(f"⚠ Відома обмеженість: моделі погано розрізняють ліву і праву сторону (двері, фари, дзеркала) - "
                       f"горизонтальне відображення fliplr = 0,5 без заміни міток сторони. Частка правильної сторони на тесті: "
                       f"{fmt(rate.min() * 100, 1)}-{fmt(rate.max() * 100, 1)} %.{mine}")
        conf = st.slider("Поріг впевненості", 0.05, 0.95, 0.25, 0.05)
        samples = sorted((root / "samples").glob("*.jpg")) if (root / "samples").exists() else []
        up = st.file_uploader("Нове фото автомобіля (JPG, PNG, WEBP)", type=["jpg", "jpeg", "png", "webp"])
        pick = None
        if samples:
            pick = st.selectbox("...або приклад із тестової вибірки", range(len(samples)), format_func=lambda i: f"Приклад {i + 1}")
    try:
        from ultralytics import YOLO  # noqa
        have_ul = True
    except Exception:
        have_ul = False

    @st.cache_resource(show_spinner="Завантаження моделі...")
    def get_model(path: str):
        from ultralytics import YOLO
        return YOLO(path)

    with c2:
        if not have_ul:
            st.error("Для перевірки на фото встановіть ultralytics (див. README).")
        else:
            from PIL import Image
            img = Image.open(up).convert("RGB") if up is not None else (Image.open(samples[pick]).convert("RGB") if samples else None)
            if img is not None:
                model = get_model(str(w))
                res = model.predict(np.array(img)[:, :, ::-1], conf=conf, verbose=False, device="cpu")[0]
                a, b = st.columns(2)
                a.image(img, caption="Вхідне фото", use_container_width=True)
                b.image(res.plot()[:, :, ::-1], caption=f"Сегментація {r.label}", use_container_width=True)
                rows = []
                if res.boxes is not None and len(res.boxes):
                    areas = (res.masks.data.cpu().numpy().reshape(len(res.boxes), -1).mean(axis=1) * 100
                             if res.masks is not None else [np.nan] * len(res.boxes))
                    for c, p, ar in zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), areas):
                        nm = res.names[int(c)]
                        rows.append({"Деталь": ua(nm), "Клас": nm, "Впевненість": round(p, 3), "Площа маски, %": round(float(ar), 1)})
                if rows:
                    st.dataframe(pd.DataFrame(rows).sort_values("Впевненість", ascending=False), hide_index=True, use_container_width=True)
                else:
                    st.info("Деталей з такою впевненістю не знайдено.")
    st.markdown("#### Підключення через програмний інтерфейс")
    note("<b>Заплановано.</b> Програмний інтерфейс хмарного сервісу CarPartSeg ще не розгорнуто; нижче - проєкт формату запиту й відповіді.")
    a, b = st.columns(2)
    a.code('curl -X POST https://api.carpartseg.example/v1/segment \\\n  -H "Authorization: Bearer <API_KEY>" \\\n'
           '  -F "image=@car.jpg" -F "conf=0.25"', language="bash")
    b.code('{\n  "model": "yolo26n_freeze0",\n  "parts": [\n    {"class": "front_bumper", "confidence": 0.91,\n'
           '     "box": [x1, y1, x2, y2], "polygon": [[x, y], ...]}\n  ]\n}', language="json")
