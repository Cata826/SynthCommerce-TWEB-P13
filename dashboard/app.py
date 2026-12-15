"""Dashboardul de cercetare SynthCommerce."""
from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 123, 2026]
MODELS = ["baseline", "ctgan", "tvae"]
FINAL = ROOT / "results_final"
HOLDOUT = ROOT / "results_holdout"
DEV = ROOT / "results_v2"

COLORS = {
    "dummy": "#9ca3af",
    "real": "#475569",
    "real_train": "#475569",
    "real_test": "#64748b",
    "real_holdout": "#64748b",
    "baseline": "#d97706",
    "ctgan": "#2563eb",
    "tvae": "#059669",
}
MODEL_NAMES = {
    "dummy": "Dummy",
    "real": "Real",
    "real_train": "Real - antrenare",
    "real_test": "Real - validare",
    "real_holdout": "Real - holdout",
    "baseline": "Baseline",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
}
HEADER_NAMES = {
    "model": "Model",
    "seed": "Seed",
    "f1": "F1",
    "f1_mean": "F1 mediu",
    "f1_std": "Abatere F1",
    "auc": "ROC-AUC",
    "auc_mean": "ROC-AUC mediu",
    "balanced_accuracy": "Acuratețe echilibrată",
    "mae": "MAE",
    "mae_mean": "MAE mediu",
    "rmse": "RMSE",
    "rmse_mean": "RMSE mediu",
    "r2": "R²",
    "r2_mean": "R² mediu",
    "mean_ks": "Media KS",
    "mean_tvd": "Media TVD",
    "spearman_mean_abs_difference": "Diferență mediană Spearman",
    "product_price_median_mae": "Eroare mediană preț produs",
    "exact_match_pct": "Potriviri exacte (%)",
    "median_dcr": "DCR median",
    "p05_dcr": "DCR percentila 5",
    "median_nndr": "NNDR median",
    "training_seconds": "Timp antrenare (min)",
    "generation_seconds": "Timp generare (s)",
    "count": "Număr",
    "share": "Proporție",
    "StockCode": "StockCode",
}

st.set_page_config(
    page_title="SynthCommerce | P13",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {max-width: 1450px; padding-top: 1.5rem;}
    [data-testid="stMetric"] {
        border: 1px solid rgba(148,163,184,.28);
        border-radius: 12px;
        padding: 12px 14px;
        background: rgba(148,163,184,.06);
    }
    [data-testid="stMetricLabel"] {font-size: 0.78rem; font-weight: 600;}
    [data-testid="stMetricValue"] {font-size: 1.45rem;}
    [data-testid="stExpander"] {border: 1px solid rgba(148,163,184,.22); border-radius: 10px;}
    .intro {font-size: 1.02rem; line-height: 1.55; margin-bottom: .35rem;}
    .workflow {display:flex; gap:.45rem; align-items:center; flex-wrap:wrap;
               font-weight:600; padding:.65rem 0;}
    .workflow span {border:1px solid rgba(148,163,184,.35); border-radius:8px;
                    padding:.38rem .65rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_csv(path, modified):
    return pd.read_csv(path, dtype={"StockCode": str})


def load(path):
    if not path.is_file():
        return pd.DataFrame()
    return read_csv(str(path), path.stat().st_mtime_ns)


def load_json(path):
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def experiment(seed=42, top=1000):
    return ROOT / "experiments" / f"rows_100000_top_{top}_seed_{seed}"


def display_table(df, label, download=True):
    if df.empty:
        st.info("Nu există date salvate pentru această secțiune.")
        return
    table = df.rename(columns={c: HEADER_NAMES.get(c, c) for c in df.columns})
    st.dataframe(table, hide_index=True, use_container_width=True)
    if download:
        st.download_button(
            "Descarcă tabelul CSV",
            df.to_csv(index=False).encode("utf-8"),
            f"{label}.csv",
            "text/csv",
            key=f"download_{label}",
        )


def value(df, model, metric):
    if df.empty or "model" not in df or metric not in df:
        return float("nan")
    rows = df.loc[df["model"].eq(model), metric]
    return float(rows.iloc[0]) if not rows.empty else float("nan")


def metric_label(metric):
    base = metric.removesuffix("_mean").removesuffix("_pct")
    return HEADER_NAMES.get(metric, HEADER_NAMES.get(base, base.replace("_", " ").title()))


def metric_chart(df, metric, title, x="model", unit=None, ascending=False):
    if df.empty:
        return
    mean = f"{metric}_mean"
    y = mean if mean in df.columns else metric
    if y not in df.columns:
        return
    std = f"{metric}_std"
    plot = df.copy()
    if "model" in plot:
        plot["Model"] = plot["model"].map(MODEL_NAMES).fillna(plot["model"])
    elif x == "seed":
        plot["Seed"] = plot["seed"].astype(str)
    xcol = "Model" if "model" in plot else ("Seed" if x == "seed" else x)
    errors = std if std in plot.columns else None

    if unit == "percent" and metric == "exact_match_pct":
        text = plot[y].map(lambda v: f"{v:.2f}%")
    elif unit == "percent":
        plot[y] = plot[y] * 100
        if errors:
            plot[errors] = plot[errors] * 100
        text = plot[y].map(lambda v: f"{v:.2f}%")
    elif unit == "GBP":
        text = plot[y].map(lambda v: f"£{v:.3f}")
    elif unit == "minutes":
        text = (plot[y] / 60).map(lambda v: f"{v:.2f} min")
    elif unit == "seconds":
        text = plot[y].map(lambda v: f"{v:.2f} s")
    else:
        text = plot[y].map(lambda v: f"{v:.4f}")

    fig = px.bar(
        plot,
        x=xcol,
        y=y,
        color="Model" if "model" in plot else None,
        error_y=errors,
        text=text,
        color_discrete_map={MODEL_NAMES[k]: v for k, v in COLORS.items()},
        title=title,
        labels={y: metric_label(metric), xcol: "Model" if "model" in plot else "Seed"},
    )
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        barmode="group",
        margin=dict(l=20, r=20, t=55, b=20),
        height=380,
        legend=dict(orientation="h", y=1.02, yanchor="bottom", x=1, xanchor="right"),
    )
    st.plotly_chart(fig, use_container_width=True)


def page_header(title, intro, evaluation):
    st.title(title)
    st.markdown(f'<p class="intro">{intro}</p>', unsafe_allow_html=True)
    st.caption(f"Ce se măsoară: {evaluation}")


def interpretation(text):
    st.info(text)


# Sidebar
st.sidebar.title("SynthCommerce")
st.sidebar.caption("Panou academic • P13")
st.sidebar.subheader("GENERAL")
selected_page = st.sidebar.radio(
    "Navigare",
    [
        "Prezentare generală",
        "Generare de date",
        "Explorarea datelor",
        "Experimente E1–E5",
        "Fidelitate statistică",
        "Utilitate Machine Learning",
        "Confidențialitate",
        "Performanță computațională",
        "Validare finală",
    ],
    format_func=lambda x: x,
    label_visibility="collapsed",
)
if selected_page == "Prezentare generală":
    page_header(
        "Prezentare generală",
        "SynthCommerce compară trei metode de generare a datelor comerciale sintetice pentru a determina cât de realiste, utile pentru predicții și apropiate de înregistrările originale sunt datele obținute.",
        "fidelitatea față de datele reale, utilitatea pentru modele ML, riscurile empirice de confidențialitate și timpul de calcul.",
    )

    cfg = load_json(HOLDOUT / "seed_42" / "config.json")
    val = load_json(experiment(42, 1000) / "results_v2" / "config.json")
    c1, c2, c3 = st.columns(3)
    c1.metric("Rânduri de antrenare", f"{cfg.get('train_rows', 80128):,}")
    c2.metric("Rânduri de validare", f"{val.get('validation_rows', 19863):,}")
    c3.metric("Rânduri holdout independente", f"{cfg.get('holdout_rows', 193903):,}")
    st.caption(
        "Antrenarea învață generatoarele. Validarea compară configurațiile. Holdoutul este păstrat independent pentru evaluarea finală."
    )

    f = load(HOLDOUT / "classification_summary.csv")
    r = load(HOLDOUT / "regression_summary.csv")
    p = load(FINAL / "privacy_summary.csv")
    real_f1 = value(f, "real", "f1_mean")
    tvae_f1 = value(f, "tvae", "f1_mean")
    p_q = p[p["scale"].eq("q05_q95")] if not p.empty else p

    k1, k2, k3 = st.columns(3)
    k1.metric(
        "TVAE – raportul F1 față de Real",
        f"{100*tvae_f1/real_f1:.2f}%" if real_f1 > 0 else "N/A",
        help="Procent din F1-ul obținut pe date reale care este păstrat de TVAE. Nu este acuratețea clasificării.",
    )
    k2.metric(
        "TVAE – MAE holdout",
        f"£{value(r, 'tvae', 'mae_mean'):.3f}",
        help="Eroarea absolută medie a predicției prețului.",
    )
    k3.metric(
        "CTGAN – potriviri exacte",
        f"{value(p_q, 'ctgan', 'exact_match_pct_mean'):.4f}%",
        help="Proporția dintre înregistrările generate și cele din datele de antrenare.",
    )

    st.markdown(
        '<div class="workflow"><span>Online Retail II</span><b>→</b>'
        '<span>Preprocesare</span><b>→</b><span>Baseline / CTGAN / TVAE</span>'
        '<b>→</b><span>Seturi sintetice</span><b>→</b><span>Evaluare</span>'
        '<b>→</b><span>Dashboard</span></div>',
        unsafe_allow_html=True,
    )

    st.subheader("Rezultatul principal pe holdout")
    if not f.empty:
        metric_chart(f, "f1", "F1 pe datele independente de holdout", unit="percent")

    m1, m2, m3 = st.columns(3)
    with m1:
        st.markdown("**Baseline**")
        st.caption("Reia independent valorile fiecărei coloane. Este simplu, rapid și reproduce bine distribuțiile individuale.")
    with m2:
        st.markdown("**CTGAN**")
        st.caption("Rețea adversarială pentru tabele. Învață relații condiționate, dar poate fi instabilă pe categorii rare.")
    with m3:
        st.markdown("**TVAE**")
        st.caption("Autoencoder variational. Învață o reprezentare compactă și oferă cea mai bună utilitate predictivă aici.")

    st.subheader("Concluzii principale")
    a, b = st.columns(2)
    with a:
        st.success("Baseline reproduce foarte bine distribuțiile individuale.")
        st.success("TVAE păstrează cea mai mare utilitate predictivă dintre generatoarele sintetice.")
    with b:
        st.success("CTGAN produce cele mai puține potriviri exacte în măsurătorile disponibile.")
        st.warning("Niciun generator nu garantează anonimizarea; rezultatele sunt doar indicatori empirici.")

    with st.expander("Raport tehnic de preprocesare"):
        st.json(load_json(experiment(42, 1000) / "processed" / "preprocessing_report.json"))
    with st.expander("Configurare tehnică de holdout"):
        st.json(cfg)


elif selected_page == "Generare de date":
    page_header(
        "Generare de date",
        "Testați generația nouă direct în sesiune. Rezultatele sintetice sunt create numai în memorie și nu modifică fișierele experimentale.",
        "randament și viteza de generare cu seed-ul 42, fără recalcularea sau retrenarea modelelor.",
    )

    c1, c2 = st.columns([2, 1])
    with c1:
        name = st.selectbox(
            "Metodă de generare",
            MODELS,
            format_func=lambda x: {"baseline": "Baseline", "ctgan": "CTGAN", "tvae": "TVAE"}[x],
        )
    with c2:
        n = st.number_input("Număr de rânduri", 1, 100000, 1000, 100)

    st.caption(
        "Baseline: amestecă independent valorile reale. "
        "CTGAN: generează rânduri printr-o rețea adversarială. "
        "TVAE: generează rânduri printr-un model autoencoder variational."
    )

    seed = 42
    exp = experiment(seed, 1000)
    if st.button("Generează date sintetice", type="primary"):
        st.session_state.pop("generated", None)
        try:
            start = time.perf_counter()
            with st.spinner("Se generează setul..."):
                if name == "baseline":
                    train = load(exp / "processed" / "real_train.csv")
                    if train.empty:
                        raise ValueError("Setul de antrenare nu există.")
                    rng = np.random.default_rng(seed)
                    df = pd.DataFrame(
                        {c: rng.choice(train[c].to_numpy(), size=int(n), replace=True)
                         for c in train.columns}
                    )
                else:
                    from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
                    cls = CTGANSynthesizer if name == "ctgan" else TVAESynthesizer
                    model_path = exp / "models" / f"{name}.pkl"
                    df = cls.load(str(model_path)).sample(num_rows=int(n))
            st.session_state["generated"] = (seed, name, df, time.perf_counter() - start)
        except Exception as exc:
            st.error(f"Generarea a eșuat: {exc}")

    if "generated" in st.session_state:
        s, m, df, elapsed = st.session_state["generated"]
        st.success(f"{MODEL_NAMES[m]}: {len(df):,} rânduri generate în {elapsed:.2f} secunde.")
        st.dataframe(df.head(100), hide_index=True, use_container_width=True)
        st.download_button(
            "Descarcă datele generate",
            df.to_csv(index=False).encode("utf-8"),
            f"{m}_seed_{s}_demo.csv",
            "text/csv",
        )

    with st.expander("Date sintetice salvate în experiment"):
        saved = load(exp / "synthetic" / f"{name}.csv")
        st.dataframe(saved.head(50), hide_index=True, use_container_width=True)


elif selected_page == "Explorarea datelor":
    page_header(
        "Explorarea datelor",
        "Comparați vizual datele reale și seturile sintetice. Măsurați distribuțiile unei singure coloane fără a modifica modele sau rezultate.",
        "forma distribuțiilor, valorile dominante și diferențele dintre seturile de date.",
    )
    exp = experiment(42, 1000)
    sources = {
        "Real - antrenare": exp / "processed" / "real_train.csv",
        "Real - validare": exp / "processed" / "real_test.csv",
        "Real - holdout": exp / "processed" / "real_holdout.csv",
        **{MODEL_NAMES[m]: exp / "synthetic" / f"{m}.csv" for m in MODELS},
    }
    name = st.selectbox("Set de date", list(sources))
    df = load(sources[name])
    if df.empty:
        st.warning("Setul selectat nu este disponibil.")
    else:
        c1, c2, c3 = st.columns(3)
        c1.metric("Rânduri", f"{len(df):,}")
        c2.metric("Coloane", len(df.columns))
        c3.metric("Categorii StockCode", df["StockCode"].nunique() if "StockCode" in df else "N/A")
        tab1, tab2, tab3 = st.tabs(["Valori", "Statistici", "Vizualizare"])
        with tab1:
            st.dataframe(df.head(100), hide_index=True, use_container_width=True)
            st.download_button(
                "Descarcă CSV",
                df.to_csv(index=False).encode("utf-8"),
                f"{name}.csv",
                "text/csv",
            )
        with tab2:
            display_table(df.describe(include="all").T.reset_index().rename(columns={"index": "Coloană"}),
                          "statistici", download=False)
        with tab3:
            col = st.selectbox("Atribut", list(df.columns))
            if pd.api.types.is_numeric_dtype(df[col]):
                fig = px.histogram(df, x=col, nbins=60, color_discrete_sequence=["#2563eb"])
                fig.update_layout(height=390, margin=dict(l=20, r=20, t=25, b=20))
                st.plotly_chart(fig, use_container_width=True)
            else:
                counts = df[col].value_counts().head(20).rename_axis(col).reset_index(name="count")
                fig = px.bar(counts, x=col, y="count", text="count", color_discrete_sequence=["#2563eb"])
                fig.update_traces(textposition="outside")
                fig.update_layout(height=390, margin=dict(l=20, r=20, t=25, b=20))
                st.plotly_chart(fig, use_container_width=True)


elif selected_page == "Experimente E1–E5":
    page_header(
        "Experimente E1–E5",
        "Sunt comparate pașii experimentali care au dus la configurația finală. Fiecare etapă schimbă dimensiunea datelor, numărul de categorii sau epocile.",
        "consecințele antrenării pe mai multe configurații asupra utilității, fidelității și performanței.",
    )
    tab1, tab2, tab3 = st.tabs(["Configurarea experimentelor", "Evoluția metricii", "Rezultate pe seed-uri"])
    with tab1:
        experiments = pd.DataFrame([
            ["E1", "19.948", "201", "30"],
            ["E2", "19.948", "201", "100"],
            ["E3", "19.948", "201", "300"],
            ["E4", "99.991", "201", "300"],
            ["E5", "99.991", "1.001", "300"],
        ], columns=["Experiment", "Rânduri selectate", "Categorii de produse", "Epoci"])
        st.dataframe(experiments, hide_index=True, use_container_width=True)
        st.caption("Numărul de categorii include categoria OTHER. E5 este configurația finală.")
    with tab2:
        old = load(DEV / "classification.csv")
        frames = []
        if not old.empty:
            for i, e in enumerate([30, 100, 300], 1):
                d = old[old["epochs"].eq(e)].copy()
                d["experiment"] = f"E{i} • {e} epoci"
                frames.append(d)
        for i, top in [(4, 200), (5, 1000)]:
            d = load(experiment(42, top) / "results_v2" / "classification.csv")
            if not d.empty:
                # E4/E5 result files contain the selected 300-epoch run and
                # therefore do not include an epochs column.
                if "epochs" in d.columns:
                    d = d[d["epochs"].eq(300)].copy()
                d["experiment"] = f"E{i} • {top} categorii"
                frames.append(d)
        if frames:
            df = pd.concat(frames, ignore_index=True)
            metric = st.selectbox("Metrică", ["f1", "auc"])
            plot = df.rename(columns={"experiment": "experiment"})
            mean_col = f"{metric}_mean" if f"{metric}_mean" in plot else metric
            fig = px.bar(
                plot, x="experiment", y=mean_col, color="model",
                barmode="group", color_discrete_map=COLORS,
                text=plot[mean_col].map(lambda v: f"{v:.3f}") if mean_col in plot else None,
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=400, margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig, use_container_width=True)
            display_table(df, "comparatie_experimente")
        interpretation("E1–E3 izolează efectul epocilor pe setul de dezvoltare. E4–E5 compară mai multe rânduri și categorii, dar nu trebuie interpretate ca un experiment perfect controlat.")
    with tab3:
        df = load(FINAL / "classification_all_seeds.csv")
        if not df.empty:
            fig = px.box(
                df, x="model", y="f1", color="model", color_discrete_map=COLORS,
                labels={"x": "Model", "f1": "F1"},
            )
            fig.update_layout(showlegend=False, height=400, margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig, use_container_width=True)
            display_table(df, "f1_seeduri")


elif selected_page == "Fidelitate statistică":
    page_header(
        "Fidelitate statistică",
        "Această pagină verifică dacă datele sintetice arată similar cu datele reale. Fidelitatea este o comparație a distribuțiilor, nu o măsură a confidențialității.",
        "statistici numerice și categoriale, relații între coloane și acoperirea produselor.",
    )
    df = load(FINAL / "fidelity_summary.csv")
    tabs = st.tabs(["Indicatori principali", "Distribuții", "Corelații"])
    with tabs[0]:
        if not df.empty:
            c1, c2 = st.columns(2)
            with c1:
                metric_chart(df, "mean_ks", "Distanță distribuții numerice - KS mediu")
                metric_chart(df, "mean_tvd", "Distanță categorii - TVD mediu")
            with c2:
                metric_chart(df, "spearman_mean_abs_difference", "Diferență între corelațiile Spearman")
                metric_chart(df, "product_price_median_mae", "Eroarea mediană a prețului per produs", unit="GBP")
            display_table(df, "fidelitate")
        interpretation("Valori mai mici indică de obicei distribuții mai apropiate. Baseline este cel mai bun la distribuții individuale; TVAE este competitiv la relațiile dintre variabile.")
    with tabs[1]:
        exp = experiment(42, 1000)
        train = load(exp / "processed" / "real_train.csv")
        frames = []
        for name in ["real_train", *MODELS]:
            part = train if name == "real_train" else load(exp / "synthetic" / f"{name}.csv")
            if not part.empty:
                frames.append(part.assign(model=name))
        if frames:
            d = pd.concat(frames, ignore_index=True)
            d["TransactionValue"] = d["Quantity"] * d["Price"]
            col = st.selectbox("Atribut vizualizat", ["Quantity", "Price", "TransactionValue", "Month", "DayOfWeek", "Hour", "StockCode", "Country"])
            if col in ["StockCode", "Country"]:
                top = d[d["model"].eq("real_train")][col].value_counts().head(15).index
                freq = d[d[col].isin(top)].groupby("model")[col].value_counts(normalize=True).rename("share").reset_index()
                fig = px.bar(freq, x=col, y="share", color="model", barmode="group", color_discrete_map=COLORS)
                fig.update_layout(height=400, margin=dict(l=20, r=20, t=25, b=20))
                st.plotly_chart(fig, use_container_width=True)
            else:
                fig = px.ecdf(d, x=col, color="model", color_discrete_map=COLORS)
                fig.update_layout(height=400, margin=dict(l=20, r=20, t=25, b=20))
                st.plotly_chart(fig, use_container_width=True)
    with tabs[2]:
        exp = experiment(42, 1000)
        train = load(exp / "processed" / "real_train.csv")
        frames = []
        for name in ["real_train", *MODELS]:
            part = train if name == "real_train" else load(exp / "synthetic" / f"{name}.csv")
            if not part.empty:
                frames.append(part.assign(model=name))
        if frames:
            d = pd.concat(frames, ignore_index=True)
            cols = ["Quantity", "Price", "Month", "DayOfWeek", "Hour"]
            corr = d[d["model"].isin(["real_train", "baseline", "ctgan", "tvae"])]
            for model, part in corr.groupby("model"):
                fig = px.imshow(
                    part[cols].corr(method="spearman"),
                    zmin=-1, zmax=1, text_auto=".2f",
                    color_continuous_scale="RdBu_r",
                    title=MODEL_NAMES.get(model, model),
                )
                fig.update_layout(height=330, margin=dict(l=20, r=20, t=55, b=20))
                st.plotly_chart(fig, use_container_width=True)

    with st.expander("Detalii tehnice: statistici descriptive și diagnostice"):
        display_table(load(FINAL / "diagnostics_summary.csv"), "diagnostice")
        display_table(load(exp / "results_v2" / "distribution_metrics.csv"), "metrici_pe_coloana")


elif selected_page == "Utilitate Machine Learning":
    page_header(
        "Utilitate Machine Learning",
        "Evaluăm dacă modelele antrenate pe date sintetice păstrează capacitatea de a prezice rezultate pe date reale.",
        "F1, ROC-AUC și MAE folosind protocolul Train-on-Synthetic-Test-on-Real.",
    )
    tabs = st.tabs(["Clasificare – validare", "Clasificare – holdout", "Regresie"])
    with tabs[0]:
        c = load(FINAL / "classification_summary.csv")
        if not c.empty:
            a, b = st.columns(2)
            with a:
                metric_chart(c, "f1", "F1 pe validare", unit="percent")
                metric_chart(c, "balanced_accuracy", "Acuratețe echilibrată", unit="percent")
            with b:
                metric_chart(c, "auc", "ROC-AUC", unit="percent")
            display_table(c, "clasificare_validare")
        interpretation("F1 este mai relevant decât acuratețea deoarece clasa pozitivă este dezechilibrată.")
    with tabs[1]:
        c = load(HOLDOUT / "classification_summary.csv")
        if not c.empty:
            metric_chart(c, "f1", "F1 pe holdout-ul independent", unit="percent")
            display_table(c, "clasificare_holdout")
        real = value(c, "real", "f1_mean")
        tvae = value(c, "tvae", "f1_mean")
        st.success(f"TVAE păstrează {100*tvae/real:.2f}% din F1-ul Real, dacă Real este folosit ca referință.")
    with tabs[2]:
        r = load(HOLDOUT / "regression_summary.csv")
        if not r.empty:
            a, b = st.columns(2)
            with a:
                metric_chart(r, "mae", "MAE pentru prețul produsului", unit="GBP")
            with b:
                metric_chart(r, "rmse", "RMSE pentru prețul produsului", unit="GBP")
            display_table(r, "regresie_holdout")
        interpretation("MAE și RMSE sunt exprimate în lire sterline. O eroare mai mică este mai bună.")


elif selected_page == "Confidențialitate":
    page_header(
        "Confidențialitate",
        "Indicatorii empirici verifică dacă înregistrările generate sunt identice sau apropiate de cele reale.",
        "potriviri exacte, distanțe față de cel mai apropiat vecin și raportul NNDR.",
    )
    role = st.radio("Referință", ["Rezultate finale", "Holdout independent"], horizontal=True)
    folder = HOLDOUT if role == "Holdout independent" else FINAL
    scale = st.radio("Scalarea numerică", ["q05_q95", "minmax"], horizontal=True)
    df = load(folder / "privacy_summary.csv")
    if not df.empty:
        df = df[df["scale"].eq(scale)]
        c1, c2 = st.columns(2)
        with c1:
            metric_chart(df, "exact_match_pct", "Proporția potrivirilor exacte", unit="percent")
            metric_chart(df, "median_dcr", "DCR median")
        with c2:
            metric_chart(df, "p05_dcr", "DCR - percentila 5")
            metric_chart(df, "median_nndr", "NNDR median")
        display_table(df, "confidentialitate")
    st.warning(
        "Aceste măsuri nu sunt confidențialitate diferențială și nu constituie o garanție formală de anonimizare."
        " O distanță mare poate reflecta și o fidelitate slabă."
    )


elif selected_page == "Performanță computațională":
    page_header(
        "Performanță computațională",
        "Comparația arată cât durează antrenarea și generarea datelor pentru fiecare metodă.",
        "durata antrenării în minute și durata generării în secunde, mediată pe cele trei seed-uri.",
    )
    df = load(FINAL / "performance_summary.csv")
    if not df.empty:
        c1, c2 = st.columns(2)
        with c1:
            metric_chart(df, "training_seconds", "Timp de antrenare", unit="minutes")
        with c2:
            metric_chart(df, "generation_seconds", "Timp de generare", unit="seconds")
        display_table(df, "performanta")
    interpretation(
        "Timpii sunt observați pe hardware-ul experimental și pot varia. CTGAN necesită de obicei cel mai mult timp de antrenare; Baseline este aproape instantaneu."
    )
    with st.expander("Rezultate pe cele trei seed-uri"):
        display_table(load(FINAL / "performance_all_seeds.csv"), "performanta_seeduri")


elif selected_page == "Validare finală":
    page_header(
        "Validare finală",
        "Această pagină reunește evaluarea independentă a configurației E5 pe datele holdout.",
        "compararea Real, Dummy, Baseline, CTGAN și TVAE pe date pe care configurația nu le-a folosit pentru selecție.",
    )
    c = load(HOLDOUT / "classification_summary.csv")
    r = load(HOLDOUT / "regression_summary.csv")

    tabs = st.tabs(["Clasificare", "Regresie", "Compararea evaluărilor"])
    with tabs[0]:
        if not c.empty:
            metric_chart(c, "f1", "F1 pe validarea finală", unit="percent")
            display_table(c, "validare_finala_clasificare")
    with tabs[1]:
        if not r.empty:
            a, b = st.columns(2)
            with a:
                metric_chart(r, "mae", "MAE preț în GBP", unit="GBP")
            with b:
                metric_chart(r, "rmse", "RMSE preț în GBP", unit="GBP")
            display_table(r, "validare_finala_regresie")
    with tabs[2]:
        frames = []
        for folder, split in [(FINAL, "Validare"), (HOLDOUT, "Holdout")]:
            part = load(folder / "classification_summary.csv")
            if not part.empty:
                frames.append(part.assign(split=split))
        if frames:
            df = pd.concat(frames, ignore_index=True)
            fig = px.bar(
                df, x="model", y="f1_mean", color="split", barmode="group",
                text=df["f1_mean"].map(lambda v: f"{v:.3f}"),
                color_discrete_sequence=["#94a3b8", "#2563eb"],
                labels={"f1_mean": "F1", "model": "Model", "split": "Evaluare"},
            )
            fig.update_traces(textposition="outside")
            fig.update_layout(height=400, margin=dict(l=20, r=20, t=35, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with st.expander("Configurare holdout – seed 42"):
        st.json(load_json(HOLDOUT / "seed_42" / "config.json"))

    interpretation(
        "TVAE oferă cea mai bună utilitate predictivă dintre generatoarele sintetice. "
        "Baseline este mai puternic la fidelitate individuală, iar CTGAN reduce potrivirile exacte. "
        "Rezultatele empirice nu demonstrează anonimizarea."
    )
