from __future__ import annotations

from io import BytesIO

import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


st.set_page_config(
    page_title="Luma · Image recognition",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root { --ink:#17231e; --muted:#718078; --line:#e4e9e3; --paper:#f8faf7; --green:#426b54; }
    .stApp { background:var(--paper); color:var(--ink); font-family:'DM Sans',sans-serif; }
    .block-container { max-width:1180px; padding:1.25rem 2.2rem 4rem; }
    header[data-testid="stHeader"] { background:transparent; }
    #MainMenu, footer { visibility:hidden; }
    .topbar { display:flex; justify-content:space-between; align-items:center; padding:10px 0 20px; border-bottom:1px solid var(--line); }
    .brand { font:800 19px Manrope,sans-serif; letter-spacing:-.8px; color:var(--ink); }
    .brand i { color:#72937c; font-style:normal; }
    .topnote { color:var(--muted); font:11px 'DM Mono',monospace; letter-spacing:1px; text-transform:uppercase; }
    .intro { padding:40px 0 26px; }
    .eyebrow { color:var(--green); font:500 11px 'DM Mono',monospace; text-transform:uppercase; letter-spacing:1.6px; }
    h1 { font:600 clamp(34px,5vw,55px) Manrope,sans-serif !important; letter-spacing:-2.8px !important; line-height:1.08 !important; margin:10px 0 12px !important; color:var(--ink) !important; }
    .lede { font-size:15px; line-height:1.7; color:#68766e; max-width:600px; }
    .panel-title { font:700 13px Manrope,sans-serif; letter-spacing:.1px; margin-bottom:3px; }
    .panel-sub { color:var(--muted); font-size:12px; margin-bottom:17px; }
    .empty { border:1px dashed #cad5cc; border-radius:10px; background:#fbfcfa; min-height:265px; display:flex; flex-direction:column; align-items:center; justify-content:center; text-align:center; color:#77857b; padding:20px; }
    .empty .icon { font-size:30px; color:#789580; margin-bottom:12px; }
    .empty strong { color:#34463a; font:600 14px Manrope,sans-serif; }
    .empty span { font-size:12px; margin-top:7px; }
    .metric { color:var(--muted); font:10px 'DM Mono',monospace; letter-spacing:1px; text-transform:uppercase; margin:20px 0 5px; }
    .predicted { color:var(--ink); font:700 27px Manrope,sans-serif; letter-spacing:-.7px; line-height:1.2; text-transform:capitalize; }
    .score { color:var(--green); font:500 13px 'DM Mono',monospace; margin-top:6px; }
    .result-row { display:flex; justify-content:space-between; color:#45534a; font-size:12px; margin:13px 0 5px; text-transform:capitalize; }
    .fine { color:var(--muted); font-size:11px; line-height:1.55; margin-top:16px; }
    .stButton button { border-radius:8px; background:#426b54; border:1px solid #426b54; color:white; font-weight:600; }
    .stButton button:hover { color:white; background:#345640; border-color:#345640; }
    [data-testid="stFileUploader"] section { background:#fbfcfa; border:1px dashed #cad5cc; border-radius:10px; }
    .foot { border-top:1px solid var(--line); margin-top:24px; padding-top:15px; color:#87938a; font:10px 'DM Mono',monospace; letter-spacing:.4px; }
    @media(max-width:700px){ .block-container{padding:1rem 1rem 3rem}.intro{padding-top:28px} }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Load the pretrained model once and reuse it between Streamlit reruns."""
    weights = MobileNet_V3_Small_Weights.DEFAULT
    model = mobilenet_v3_small(weights=weights)
    model.eval()
    return model, weights.transforms(), weights.meta["categories"]


def classify(image: Image.Image, model, transform, categories):
    """Return the five ImageNet labels with the highest scores."""
    tensor = transform(image).unsqueeze(0)

    with torch.inference_mode():
        probabilities = torch.nn.functional.softmax(model(tensor)[0], dim=0)

    values, indices = torch.topk(probabilities, k=5)

    return [
        (categories[index], float(score))
        for score, index in zip(values, indices)
    ]


st.markdown(
    '<div class="topbar"><div class="brand">luma<i>.</i></div>'
    '<div class="topnote">A small window into what you see</div></div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="intro"><div class="eyebrow">Image intelligence · 01</div>'
    '<h1>What’s in your image?</h1>'
    '<div class="lede">Drop in a photo and let a pretrained vision model take a look. '
    'See its best guess, explore nearby possibilities, and keep confidence in context.</div></div>',
    unsafe_allow_html=True,
)

left, right = st.columns([1.02, 0.98], gap="large")

with left:
    st.markdown(
        '<div class="panel-title">01 / Your image</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="panel-sub">Choose a JPG, PNG, or WEBP image (up to 10 MB)</div>',
        unsafe_allow_html=True,
    )

    uploaded = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="collapsed",
    )

    image = None

    if uploaded:
        if uploaded.size > 10 * 1024 * 1024:
            st.error("That file is over 10 MB. Please choose a smaller image.")
            uploaded = None
        else:
            try:
                image = ImageOps.exif_transpose(
                    Image.open(BytesIO(uploaded.getvalue()))
                ).convert("RGB")

                st.image(image, use_container_width=True)
                st.caption(f"{image.width} × {image.height} px · {uploaded.name}")

            except (UnidentifiedImageError, OSError):
                st.error("We couldn’t read that image. Try a JPG, PNG, or WEBP file.")
                uploaded = None

    if not uploaded:
        st.markdown(
            '<div class="empty"><div class="icon">◎</div>'
            '<strong>Your next image, understood.</strong>'
            '<span>Choose an image above to get started</span></div>',
            unsafe_allow_html=True,
        )

with right:
    st.markdown(
        '<div class="panel-title">02 / Recognition</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="panel-sub">Predictions from MobileNetV3 · ImageNet 1K</div>',
        unsafe_allow_html=True,
    )

    if uploaded and image is not None:
        with st.spinner("Taking a closer look…"):
            try:
                model, transform, categories = load_classifier()
                predictions = classify(image, model, transform, categories)

                label, confidence = predictions[0]

                st.markdown(
                    '<div class="metric">Best match</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="predicted">{label}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="score">{confidence:.1%} confidence</div>',
                    unsafe_allow_html=True,
                )
                st.progress(confidence)

                st.markdown(
                    '<div class="metric">Other possibilities</div>',
                    unsafe_allow_html=True,
                )

                for name, score in predictions[1:]:
                    st.markdown(
                        f'<div class="result-row"><span>{name}</span>'
                        f'<span>{score:.1%}</span></div>',
                        unsafe_allow_html=True,
                    )
                    st.progress(score)

                st.markdown(
                    '<div class="fine">Confidence reflects how strongly the model '
                    'favors a label among its 1,000 ImageNet classes. It is not a '
                    'guarantee that the label is correct.</div>',
                    unsafe_allow_html=True,
                )

            except Exception:
                st.error("The model could not load or process this image.")
                st.caption(
                    "The first run downloads the pretrained weights. Check your "
                    "internet connection, then try again."
                )
    else:
        st.markdown(
            '<div class="empty"><div class="icon">✳</div>'
            '<strong>Your results will appear here.</strong>'
            '<span>We’ll show the top match and four alternatives</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            '<div class="fine">The classifier recognizes everyday objects and '
            'categories. It may miss context, fine-grained details, or anything '
            'outside its training labels.</div>',
            unsafe_allow_html=True,
        )

st.markdown(
    '<div class="foot">POWERED BY TORCHVISION · MOBILENETV3-SMALL · '
    'RUNS LOCALLY AFTER MODEL DOWNLOAD</div>',
    unsafe_allow_html=True,
)