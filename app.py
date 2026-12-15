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

# TODO: Load the selected artifact from models/ and call its src inference
# pipeline on all valid_files using the model's training-time preprocessing.
# Display the resulting slide-level risk_2yr prediction here.
st.info(
    "Model inference is not configured yet. No prediction has been made."
)
