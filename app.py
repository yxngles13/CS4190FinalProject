import cv2
import numpy as np
from io import BytesIO

from PIL import Image, UnidentifiedImageError
import streamlit as st

from pathlib import Path
import joblib

MODEL_PATH = Path(__file__).resolve().parent / "models" / "risk2yr_pipeline.joblib"

# Cache the fitted classifier so Streamlit reruns don't reload the artifact.
@st.cache_resource
def load_classifier():
    return joblib.load(MODEL_PATH)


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


st.set_page_config(page_title="CS4190 Final Project")
st.title("CS4190 Final Project")
st.caption("Local pathology tile prediction prototype")

st.write(
    "Upload image tiles from a single slide to preview them and estimate "
    "the slide's two-year risk with the trained model."
)

uploaded_files = st.file_uploader(
    "Upload tiles for one slide",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True,
    help="Select JPG or PNG tiles that all belong to the same slide.",
)

if not uploaded_files:
    st.info("Upload one or more slide tiles to get started.")
    st.stop()

valid_files = []
invalid_files = []

for uploaded_file in uploaded_files:
    try:
        with Image.open(BytesIO(uploaded_file.getvalue())) as image:
            image.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        invalid_files.append(uploaded_file.name)
        continue

    valid_files.append(uploaded_file)

if invalid_files:
    st.warning(
        f"{len(invalid_files)} file(s) could not be decoded as images and were excluded."
    )
    st.write(", ".join(invalid_files))

if not valid_files:
    st.error("No valid image tiles were uploaded.")
    st.stop()

st.success(f"Ready to preview {len(valid_files)} valid tile(s).")
st.caption("Images are processed for preview only; this app does not save them to disk.")

page_size = 6
page_count = (len(valid_files) + page_size - 1) // page_size
page_state_key = "tile_preview_page"

if page_count > 1:
    page_index = min(st.session_state.get(page_state_key, 0), page_count - 1)
    st.session_state[page_state_key] = page_index
    first_visible_page = max(0, min(page_index - 1, page_count - 3))
    visible_pages = range(first_visible_page, min(page_count, first_visible_page + 3))
    pagination_columns = st.columns([1, *([1] * len(visible_pages)), 1])

    if pagination_columns[0].button(
        "<",
        disabled=page_index == 0,
        key="previous_tile_page",
        help="Previous page",
    ):
        st.session_state[page_state_key] = page_index - 1
        st.rerun()

    for column, visible_page in zip(pagination_columns[1:-1], visible_pages):
        if column.button(
            str(visible_page + 1),
            type="primary" if visible_page == page_index else "secondary",
            key=f"tile_page_{visible_page}",
        ):
            st.session_state[page_state_key] = visible_page
            st.rerun()

    if pagination_columns[-1].button(
        ">",
        disabled=page_index == page_count - 1,
        key="next_tile_page",
        help="Next page",
    ):
        st.session_state[page_state_key] = page_index + 1
        st.rerun()
else:
    page_index = 0

first_tile = page_index * page_size
page_files = valid_files[first_tile : first_tile + page_size]
st.caption(
    f"Showing tiles {first_tile + 1}-{first_tile + len(page_files)} of {len(valid_files)}."
)

columns = st.columns(3)
for index, uploaded_file in enumerate(page_files):
    with Image.open(BytesIO(uploaded_file.getvalue())) as image:
        image.load()
        preview = image.convert("RGB")
    columns[index % len(columns)].image(
        preview,
        caption=uploaded_file.name,
        width="stretch",
    )

if st.button("Predict slide risk", type="primary"):
    if not MODEL_PATH.is_file():
        st.error(
            f"Trained classifier not found at {MODEL_PATH}. "
            "Run model1_baseline.py to train and save it first."
        )
    else:
        import torch

        with st.spinner("Loading models and extracting tile features..."):
            encoder, transform, device = load_uni2_encoder()
            classifier = load_classifier()

            batch_size = 32
            tile_features = []
            tissue_flags = []

            for start in range(0, len(valid_files), batch_size):
                batch_files = valid_files[start : start + batch_size]
                batch_tensors = []

                for uploaded_file in batch_files:
                    with Image.open(BytesIO(uploaded_file.getvalue())) as image:
                        rgb_image = image.convert("RGB")
                        is_tissue = (
                            np.asarray(rgb_image, dtype=np.float32) / 255.0
                        ).mean() <= 0.90
                        tissue_flags.append(is_tissue)
                        batch_tensors.append(transform(rgb_image))

                batch = torch.stack(batch_tensors).to(device)
                with torch.inference_mode():
                    tile_features.append(
                        encoder(batch).float().cpu()
                    )

            all_features = torch.cat(tile_features, dim=0)
            tissue_mask = torch.tensor(tissue_flags, dtype=torch.bool)
            if not tissue_mask.any():
                st.warning(
                    "No tissue tiles were detected; averaging features from all tiles."
                )
                tissue_mask = torch.ones_like(tissue_mask)

            slide_features = (
                all_features[tissue_mask]
                .mean(dim=0)
                .numpy()
                .reshape(1, -1)
            )
            risk_probability = classifier.predict_proba(slide_features)[0, 1]

        st.metric(
            "Predicted probability of risk_2yr = 1",
            f"{risk_probability:.1%}",
        )
        st.caption(
            "Demo prediction only; not for clinical use."
        )
