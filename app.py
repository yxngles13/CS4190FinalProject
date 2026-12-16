import logging
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.results_dashboard import (
    render_exploratory_clustering,
    render_overview,
    render_supervised_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parent
BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "risk2yr_pipeline.joblib"
RESNET_MODEL_PATH = PROJECT_ROOT / "models" / "model2_resnet_logreg.joblib"
LOGGER = logging.getLogger(__name__)


# Cache fitted classifiers so Streamlit reruns don't reload their artifacts.
@st.cache_resource
def load_classifier(model_path: str):
    return joblib.load(model_path)


# Cache UNI2-h and reuse the feature-extraction notebook's model settings.
@st.cache_resource
def load_uni2_encoder():
    import timm
    import torch
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    # UNI2-h model settings from the feature-extraction notebook.
    timm_kwargs = {
        "img_size": 224,
        "patch_size": 14,
        "depth": 24,
        "num_heads": 24,
        "init_values": 1e-5,
        "embed_dim": 1536,
        "mlp_ratio": 2.66667 * 2,
        "num_classes": 0,
        "no_embed_class": True,
        "mlp_layer": timm.layers.SwiGLUPacked,
        "act_layer": torch.nn.SiLU,
        "reg_tokens": 8,
        "dynamic_img_size": True,
    }
    # Load the pretrained UNI2-h encoder
    encoder = timm.create_model(
        "hf-hub:MahmoodLab/UNI2-h",
        pretrained=True,
        **timm_kwargs,
    )
    # Create the matching image transform for the encoder.
    transform = create_transform(
        **resolve_data_config(encoder.pretrained_cfg, model=encoder)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.eval().to(device)
    # Return the encoder, matching image transform, and device for inference.
    return encoder, transform, device


# Model 2 uses ImageNet ResNet50 features, so it needs its own encoder/transform.
@st.cache_resource
def load_resnet_encoder():
    import torch
    import timm
    from timm.data import resolve_data_config
    from timm.data.transforms_factory import create_transform

    encoder = timm.create_model(
        "hf-hub:timm/resnet50.a1_in1k",
        pretrained=True,
        num_classes=0,
    )
    transform = create_transform(
        **resolve_data_config(encoder.pretrained_cfg, model=encoder)
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder.requires_grad_(False).eval().to(device)
    return encoder, transform, device


def predict_slide_score(tile_images, tissue_mask, encoder, transform, device, classifier):
    import torch

    tile_features = []
    batch_size = 32
    for start in range(0, len(tile_images), batch_size):
        batch_images = tile_images[start : start + batch_size]
        batch = torch.stack([transform(image) for image in batch_images]).to(device)
        with torch.inference_mode():
            tile_features.append(encoder(batch).float().cpu())

    all_features = torch.cat(tile_features, dim=0)
    slide_features = (
        all_features[tissue_mask].mean(dim=0).numpy().reshape(1, -1)
    )
    return float(classifier.predict_proba(slide_features)[0, 1])


def decode_patch(uploaded_file):
    with Image.open(BytesIO(uploaded_file.getvalue())) as image:
        return image.convert("RGB")


def render_patch_previews(valid_files):
    page_size = 6
    page_count = (len(valid_files) + page_size - 1) // page_size
    page_key = "patch_preview_page"
    page_index = min(st.session_state.get(page_key, 0), page_count - 1)

    if page_count > 1:
        first_visible_page = max(0, min(page_index - 1, page_count - 3))
        visible_pages = range(first_visible_page, min(page_count, first_visible_page + 3))
        pagination = st.columns(len(visible_pages) + 2)

        if pagination[0].button(
            "<", disabled=page_index == 0, key="previous_patch_page", help="Previous page"
        ):
            st.session_state[page_key] = page_index - 1
            st.rerun()

        for column, page in zip(pagination[1:-1], visible_pages):
            if column.button(
                str(page + 1), type="primary" if page == page_index else "secondary",
                key=f"patch_page_{page}",
            ):
                st.session_state[page_key] = page
                st.rerun()

        if pagination[-1].button(
            ">", disabled=page_index == page_count - 1, key="next_patch_page", help="Next page"
        ):
            st.session_state[page_key] = page_index + 1
            st.rerun()

    start = page_index * page_size
    page_files = valid_files[start : start + page_size]
    st.caption(f"Showing patches {start + 1}–{start + len(page_files)} of {len(valid_files)}.")
    columns = st.columns(3)
    for index, uploaded_file in enumerate(page_files):
        columns[index % len(columns)].image(
            decode_patch(uploaded_file), caption=uploaded_file.name, width="stretch"
        )


def score_uploaded_slide(valid_files):
    import torch

    images = [decode_patch(uploaded_file) for uploaded_file in valid_files]
    tissue_mask = torch.tensor([
        (np.asarray(image, dtype=np.float32) / 255.0).mean() <= 0.90 for image in images
    ], dtype=torch.bool)
    used_all_patches = not bool(tissue_mask.any())
    if used_all_patches:
        tissue_mask = torch.ones_like(tissue_mask)

    scores = {}
    for name, load_encoder, classifier_path in (
        ("UNI2-h", load_uni2_encoder, BASELINE_MODEL_PATH),
        ("ResNet50", load_resnet_encoder, RESNET_MODEL_PATH),
    ):
        classifier = load_classifier(str(classifier_path))
        encoder, transform, device = load_encoder()
        scores[name] = predict_slide_score(
            images, tissue_mask, encoder, transform, device, classifier
        )
    return scores, used_all_patches


def render_try_models():
    st.header("Try the models")
    st.write(
        "Upload JPG, JPEG, or PNG patches from **one slide only**. The app cannot verify "
        "that every patch belongs to the same slide. A small subset of patches may not "
        "represent the entire slide."
    )
    st.caption(
        "Outputs are model scores from `predict_proba`, shown on a percentage scale. They "
        "have not been established as calibrated probabilities and are not for clinical use."
    )

    missing_models = [
        path.name for path in (BASELINE_MODEL_PATH, RESNET_MODEL_PATH) if not path.is_file()
    ]
    if missing_models:
        files = ", ".join(f"`models/{name}`" for name in missing_models)
        st.warning(
            f"Missing fitted classifier files: {files}. Restore the saved files to run "
            "inference. You can still preview patches and use the results tabs."
        )

    uploaded_files = st.file_uploader(
        "Upload patches from one slide",
        type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="slide_patches",
    )
    # Keep scores on ordinary reruns, but never show them for a different upload.
    upload_key = tuple(
        (file.name, sha256(file.getbuffer()).hexdigest()) for file in uploaded_files
    )
    if st.session_state.get("patch_upload_key") != upload_key:
        st.session_state["patch_upload_key"] = upload_key
        st.session_state["patch_preview_page"] = 0
        st.session_state.pop("patch_run", None)
    if not uploaded_files:
        st.info("Upload one or more patches to get started.")
        return

    valid_files, invalid_names = [], []
    for file in uploaded_files:
        try:
            decode_patch(file)
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
            invalid_names.append(file.name)
        else:
            valid_files.append(file)

    if invalid_names:
        st.warning(f"Excluded {len(invalid_names)} unreadable image(s): {', '.join(invalid_names)}")
    if not valid_files:
        st.error("No valid patches were uploaded.")
        return

    st.write(f"**Valid patches: {len(valid_files)}**")
    st.caption("Images are processed in memory; the app does not save them to disk.")
    if len(valid_files) == 1:
        st.warning(
            "Only one valid patch was uploaded. This is an exploratory patch score: "
            "the models were evaluated using pooled slide features."
        )
    render_patch_previews(valid_files)

    if st.button("Run both models", type="primary", disabled=bool(missing_models)):
        with st.spinner("Loading models and extracting patch features…"):
            try:
                st.session_state["patch_run"] = score_uploaded_slide(valid_files)
            except Exception:
                LOGGER.exception("Could not score the uploaded slide patches")
                st.error(
                    "Could not score these patches. Check that the fitted classifiers are "
                    "compatible and that the pretrained weights are cached or accessible "
                    "from Hugging Face."
                )

    if "patch_run" in st.session_state:
        scores, used_all_patches = st.session_state["patch_run"]
        st.subheader("Model score for death before 24 months")
        if used_all_patches:
            st.warning("No patches met the tissue threshold, so both models used all valid patches.")
        for column, (encoder, score) in zip(st.columns(2), scores.items()):
            column.metric(f"{encoder} + logistic regression", f"{score:.1%}")


st.set_page_config(page_title="CS4190 Results Dashboard", layout="wide")
st.title("CS4190 Results Dashboard")
st.caption("Lung adenocarcinoma pathology · Death before 24 months")

# Keep the uploader rendered in the same tab on every rerun so its state survives navigation.
for tab, render in zip(
    st.tabs(["Overview", "Supervised comparison", "Exploratory clustering", "Try the models"]),
    (render_overview, render_supervised_comparison, render_exploratory_clustering, render_try_models),
):
    with tab:
        render()
