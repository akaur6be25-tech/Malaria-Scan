# MalariaScan interactive dashboard
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from malariascan import config as C  # noqa: E402
from malariascan.predict import Predictor  # noqa: E402
from malariascan.smear import analyse_smear, synthetic_smear  # noqa: E402

st.set_page_config(page_title="MalariaScan", page_icon="🔬", layout="wide")

st.markdown("""
<style>
.big-result {font-size: 1.6rem; font-weight: 700; margin-bottom: 0}
.para {color: #b5179e} .uninf {color: #2a9d8f}
.small-note {color: #6b7280; font-size: 0.85rem}
</style>""", unsafe_allow_html=True)


def available_models() -> list[Path]:
    models = sorted(C.MODELS_DIR.glob("*.keras")) + sorted((C.MODELS_DIR / "tflite").glob("*.tflite"))
    return models


@st.cache_resource(show_spinner="Loading model...")
def get_predictor(path: str) -> Predictor:
    return Predictor(path)


st.sidebar.title("🔬 MalariaScan")
st.sidebar.caption("CNN screening of Giemsa-stained thin blood-smear cells")
models = available_models()
if not models:
    st.sidebar.error("No trained model in `models/`. Run the training notebook first.")
    st.stop()
choice = st.sidebar.selectbox("Model", models, format_func=lambda p: p.name)
predictor = get_predictor(str(choice))
mode = st.sidebar.radio(
    "Operating point",
    ["screening", "youden", "default"],
    format_func={"screening": "Screening (high sensitivity)", "youden": "Balanced (Youden)",
                 "default": "Standard (0.5)"}.get,
    help="Thresholds were chosen on the validation set. Screening keeps sensitivity >= 98 %.",
)
thr = float(predictor.thresholds.get(mode, 0.5))
st.sidebar.metric("Decision threshold", f"{thr:.3f}")
st.sidebar.caption(f"Backend: **{predictor.kind}** · input {predictor.img_size}px · "
                   f"Grad-CAM {'✅' if predictor.supports_gradcam else '— (use a .keras model)'}")
st.sidebar.warning("Research prototype – decision support only, not a diagnostic device.", icon="⚠️")


def result_block(pred):
    cls = "para" if pred.label == "Parasitized" else "uninf"
    st.markdown(f"<p class='big-result {cls}'>{pred.label}</p>", unsafe_allow_html=True)
    st.progress(min(1.0, pred.prob_parasitized), text=f"P(parasitized) = {pred.prob_parasitized:.3f}")
    st.caption(f"{pred.band} · threshold {pred.threshold:.3f}")


tab1, tab2, tab3, tab4, tab5 = st.tabs(["Single cell", "Batch screening", "Whole smear (beta)",
                                        "Model report", "About & ethics"])

with tab1:
    c_in, c_out = st.columns([1, 2])
    with c_in:
        src = st.radio("Input", ["Upload image", "Camera / microscope"], horizontal=True)
        file = (st.file_uploader("Single-cell image (PNG/JPG)", type=["png", "jpg", "jpeg"])
                if src == "Upload image" else st.camera_input("Capture a cell"))
    if file is not None:
        img = Image.open(file).convert("RGB")
        pred = predictor.predict([img], mode=mode)[0]
        with c_out:
            result_block(pred)
            if predictor.supports_gradcam:
                resized, cam, _ = predictor.explain(img)
                a, b = st.columns(2)
                a.image(resized, caption="input (resized)", width="stretch")
                b.image(cam, caption="Grad-CAM: red = evidence for 'parasitized'", width="stretch")
            else:
                st.image(img, width=256)
    else:
        with c_out:
            st.info("Upload a segmented red-blood-cell image (as in the NIH dataset) or capture one with a camera.")

with tab2:
    files = st.file_uploader("Upload many cell images from one patient", type=["png", "jpg", "jpeg"],
                             accept_multiple_files=True)
    if files:
        imgs = [Image.open(f).convert("RGB") for f in files]
        preds = predictor.predict(imgs, mode=mode)
        df = pd.DataFrame([{"file": f.name, **p.to_dict()} for f, p in zip(files, preds)])
        n_pos = int((df.label == "Parasitized").sum())
        pct = 100 * n_pos / len(df)
        m1, m2, m3 = st.columns(3)
        m1.metric("Cells analysed", len(df))
        m2.metric("Flagged parasitized", n_pos)
        m3.metric("Estimated parasitaemia", f"{pct:.1f} %")
        st.dataframe(df.sort_values("prob_parasitized", ascending=False), width="stretch", hide_index=True)
        st.download_button("Download CSV report", df.to_csv(index=False).encode(), "malariascan_batch_report.csv",
                           "text/csv")
        top = df.sort_values("prob_parasitized", ascending=False).head(8)
        if len(top):
            st.subheader("Most suspicious cells")
            cols = st.columns(len(top))
            for col, (_, r) in zip(cols, top.iterrows()):
                col.image(imgs[list(df.file).index(r.file)], caption=f"{r.prob_parasitized:.2f}",
                          width="stretch")

with tab3:
    st.caption("Experimental: segments every red blood cell in a microscope field, classifies each one and "
               "estimates parasitaemia. Works best on thin smears at 100x oil immersion.")
    up = st.file_uploader("Whole thin-smear photo", type=["png", "jpg", "jpeg"], key="smear")
    demo = st.button("…or try a synthetic demo smear")
    smear_img = Image.open(up).convert("RGB") if up else (Image.fromarray(synthetic_smear()[0]) if demo else None)
    if smear_img is not None:
        with st.spinner("Segmenting and classifying cells..."):
            res = analyse_smear(smear_img, predictor, mode=mode)
        s = res["summary"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Cells detected", s["cells_detected"])
        m2.metric("Parasitized", s["parasitized_cells"])
        m3.metric("Parasitaemia", f"{s['parasitemia_pct']:.1f} %")
        st.markdown(f"**Assessment:** {s['assessment']}")
        st.image(res["annotated"], caption="magenta = flagged parasitized · teal = uninfected",
                 width="stretch")
        buf = io.BytesIO()
        Image.fromarray(res["annotated"]).save(buf, format="PNG")
        st.download_button("Download annotated image", buf.getvalue(), "smear_annotated.png", "image/png")

with tab4:
    cmp_csv = C.REPORTS_DIR / "model_comparison.csv"
    if cmp_csv.exists():
        st.subheader("Test-set comparison (patients never seen in training)")
        st.dataframe(pd.read_csv(cmp_csv), width="stretch", hide_index=True)
    key = predictor.key
    mfile = C.REPORTS_DIR / key / "metrics.json"
    if mfile.exists():
        m = json.load(open(mfile))
        d = m["test"][mode]
        cols = st.columns(5)
        for col, (k, label) in zip(cols, [("accuracy", "Accuracy"), ("recall_sensitivity", "Sensitivity"),
                                          ("specificity", "Specificity"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]):
            col.metric(label, f"{d[k]:.4f}")
    figs = [f"{key}_confusion.png", f"{key}_roc_pr.png", f"{key}_gradcam.png", f"{key}_training_curves.png",
            "model_comparison.png", "quantization.png", f"{key}_threshold.png", f"{key}_calibration.png"]
    shown = [f for f in figs if (C.FIGURES_DIR / f).exists()]
    if not shown:
        st.info("Run the evaluation scripts to populate this tab.")
    for i in range(0, len(shown), 2):
        cols = st.columns(2)
        for col, f in zip(cols, shown[i:i + 2]):
            col.image(str(C.FIGURES_DIR / f), caption=f, width="stretch")

with tab5:
    st.markdown("""
### Intended use
Decision support for trained laboratory staff screening Giemsa-stained **thin** blood smears for
*Plasmodium* infection. Every positive or uncertain result must be confirmed by a qualified microscopist.

### Not intended for
Species identification, thick smears, or stand-alone diagnosis or treatment decisions.

### Data
NIH / National Library of Medicine malaria dataset: 27,558 cell images from about 200 patients
(Chittagong Medical College Hospital, Bangladesh). Models were evaluated on **patients unseen in training**.

### Known limitations
* One hospital, one staining protocol and one camera type. Other sites may differ (domain shift), so validate locally.
* Cell-level labels only; a few labels in the public dataset are known to be noisy.
* Whole-smear segmentation is experimental.

### Privacy
Images are processed in memory and nothing is stored. No patient identifiers are needed.
""")
