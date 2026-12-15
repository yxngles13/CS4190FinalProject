import cv2
import numpy as np
from io import BytesIO

from PIL import Image, UnidentifiedImageError
import streamlit as st

st.set_page_config(page_title="CS4190 Final Project")
st.title("CS4190 Final Project")
st.caption("Local pathology tile upload prototype")

st.write(
    "Upload image tiles from a single slide to preview them. "
    "This prototype does not run a model or produce predictions yet."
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
previews = []
max_previews = 6

for uploaded_file in uploaded_files:
    try:
        with Image.open(BytesIO(uploaded_file.getvalue())) as image:
            image.load()
            dimensions = image.size
            preview = image.convert("RGB") if len(previews) < max_previews else None
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError):
        invalid_files.append(uploaded_file.name)
        continue

    valid_files.append((uploaded_file.name, dimensions))
    if preview is not None:
        previews.append((uploaded_file.name, preview))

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

columns = st.columns(3)
for index, (filename, image) in enumerate(previews):
    columns[index % len(columns)].image(image, caption=filename, width="stretch")

if len(valid_files) > len(previews):
    st.caption(f"Showing {len(previews)} of {len(valid_files)} valid tiles.")

st.info(
    "Model inference is not configured yet. No prediction has been made."
)
