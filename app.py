import cv2
import numpy as np
from io import BytesIO

from PIL import Image, UnidentifiedImageError
import streamlit as st

from pathlib import Path
import joblib

PROJECT_ROOT = Path(__file__).resolve().parent
BASELINE_MODEL_PATH = PROJECT_ROOT / "models" / "risk2yr_pipeline.joblib"
RESNET_MODEL_PATH = PROJECT_ROOT / "models" / "model2_resnet_logreg.joblib"
# Model 3 placeholder: set this to the artifact filename once the model is saved.
# MODEL3_MODEL_PATH = PROJECT_ROOT / "models" / "model3_pipeline.joblib"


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


def predict_slide_probability(tile_images, tissue_mask, encoder, transform, device, classifier):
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
    return classifier.predict_proba(slide_features)[0, 1]


st.set_page_config(page_title="CS4190 Final Project")
st.title("CS4190 Final Project")
st.caption("Pathology tile model-comparison prototype")

st.write(
    "Upload image tiles from one slide to preview them and compare the "
    "two-year risk estimates from the UNI2-h baseline and ResNet50 models."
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

if st.button("Run both models", type="primary"):
    missing_models = [
        path for path in (BASELINE_MODEL_PATH, RESNET_MODEL_PATH) if not path.is_file()
    ]
    if missing_models:
        missing_paths = "\n".join(f"- {path}" for path in missing_models)
        st.error(
            "Cannot compare models because these classifier artifacts are missing:\n"
            f"{missing_paths}"
        )
    else:
        import torch

        with st.spinner("Loading models and extracting tile features..."):
            tile_images = []
            tissue_flags = []
            for uploaded_file in valid_files:
                with Image.open(BytesIO(uploaded_file.getvalue())) as image:
                    rgb_image = image.convert("RGB")
                    tile_images.append(rgb_image)
                    tissue_flags.append(
                        (np.asarray(rgb_image, dtype=np.float32) / 255.0).mean()
                        <= 0.90
                    )

            tissue_mask = torch.tensor(tissue_flags, dtype=torch.bool)
            if not tissue_mask.any():
                st.warning(
                    "No tissue tiles were detected; both models will use all tiles."
                )
                tissue_mask = torch.ones_like(tissue_mask)

            baseline_encoder, baseline_transform, baseline_device = load_uni2_encoder()
            baseline_classifier = load_classifier(str(BASELINE_MODEL_PATH))
            baseline_probability = predict_slide_probability(
                tile_images,
                tissue_mask,
                baseline_encoder,
                baseline_transform,
                baseline_device,
                baseline_classifier,
            )

            resnet_encoder, resnet_transform, resnet_device = load_resnet_encoder()
            resnet_classifier = load_classifier(str(RESNET_MODEL_PATH))
            resnet_probability = predict_slide_probability(
                tile_images,
                tissue_mask,
                resnet_encoder,
                resnet_transform,
                resnet_device,
                resnet_classifier,
            )

            # Model 3 integration:
            # 1. Add its artifact path and cached model/encoder loader above.
            # 2. Match its training-time preprocessing and feature-pooling recipe.
            # 3. Compute its output here; use predict_slide_probability only if its
            #    training expects mean-pooled tile embeddings like Models 1 and 2.

        result_columns = st.columns(2) # change this to 3 once model3 inference is ready.
        result_columns[0].metric(
            "UNI2-h baseline: P(risk_2yr = 1)",
            f"{baseline_probability:.1%}",
        )
        result_columns[1].metric(
            "ResNet50 model: P(risk_2yr = 1)",
            f"{resnet_probability:.1%}",
        )
        # Model 3 placeholder: add a third metric/column after its inference is ready.
        # result_columns[2].metric(
        #             "Model 3: P(risk_2yr = 1)",
        #             f"{model38as_probability:.1%}",
        #         )
        st.caption(
            "Demo prediction only; not for clinical use." 
        )
