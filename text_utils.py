"""Text cleaning shared by the training script and the Streamlit app.

Keeping this in one place guarantees the model sees identical preprocessing
at training time and at prediction time.
"""
from __future__ import annotations

import re


def clean_text(value: str) -> str:
    value = re.sub(r"<[^>]+>", " ", str(value))
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    return re.sub(r"\s+", " ", value).strip()
