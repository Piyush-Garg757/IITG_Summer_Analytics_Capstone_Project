"""
src — NDVI land cover classification pipeline.

IIT Guwahati Summer Analytics 2025
"""

from src.utils import (
    load_data,
    get_ndvi_cols,
    impute_temporal,
    denoise_sg,
    engineer_features,
    preprocess,
)

from src.ml_pipeline import (
    prepare,
    tune,
    evaluate,
    predict_and_save,
    save_artefacts,
)

from src.data_stream import (
    validate,
    load_or_preprocess,
    summarise,
    save_submission,
    ensure_dirs,
)

__all__ = [
    "load_data", "get_ndvi_cols", "impute_temporal",
    "denoise_sg", "engineer_features", "preprocess",
    "prepare", "tune", "evaluate",
    "predict_and_save", "save_artefacts",
    "validate", "load_or_preprocess", "summarise",
    "save_submission", "ensure_dirs",
]
