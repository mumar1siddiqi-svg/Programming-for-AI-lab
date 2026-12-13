"""Leak-free Multi-View Feature Fusion Pipeline (fit strictly on training split)."""
from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.config import ALL_ENGINEERED_FEATURES
from src.features.multiview_extractor import extract_features_dataframe
from src.features.nlp_preprocessing import deobfuscate_text, normalize_for_tfidf


class MultiViewFeatureFusion(BaseEstimator, TransformerMixin):
    """Combines Subject TF-IDF, Body Word/Char TF-IDF, and 4-View Engineered Features.

    Supports two modes for rigorous ablation studies:
    - mode='text_only': Subject + Body word TF-IDF only (classical baseline)
    - mode='multiview': Subject Word TF-IDF + Body Word TF-IDF + Body Char n-gram TF-IDF + 64 4-View Features
    """

    def __init__(
        self,
        mode: Literal["text_only", "multiview"] = "multiview",
        non_negative: bool = False,
        max_subject_features: int = 2500,
        max_body_word_features: int = 7500,
        max_body_char_features: int = 4500,
        engineered_weight: float = 1.25,
    ) -> None:
        self.mode = mode
        self.non_negative = non_negative
        self.max_subject_features = max_subject_features
        self.max_body_word_features = max_body_word_features
        self.max_body_char_features = max_body_char_features
        self.engineered_weight = engineered_weight

    def _prepare_texts(self, df: pd.DataFrame) -> tuple[list[str], list[str], list[str]]:
        if "_subj_clean" in df.columns and "_body_clean" in df.columns and "_body_char" in df.columns:
            return (
                df["_subj_clean"].tolist(),
                df["_body_clean"].tolist(),
                df["_body_char"].tolist(),
            )
        subj_clean = [normalize_for_tfidf(str(s or "")) for s in df["subject"]]
        body_clean = [normalize_for_tfidf(str(b or "")) for b in df["body_text"]]
        body_char = [
            deobfuscate_text(f"{s or ''} {b or ''}").lower()[:4000]
            for s, b in zip(df["subject"], df["body_text"])
        ]
        return subj_clean, body_clean, body_char

    def _extract_engineered(self, df: pd.DataFrame) -> np.ndarray:
        if all(f"_eng_{c}" in df.columns for c in ALL_ENGINEERED_FEATURES):
            return df[[f"_eng_{c}" for c in ALL_ENGINEERED_FEATURES]].values
        return extract_features_dataframe(df).values

    def fit(self, X: pd.DataFrame, y=None):
        subj_clean, body_clean, body_char = self._prepare_texts(X)

        self.subj_vec_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_subject_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.body_word_vec_ = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=self.max_body_word_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.subj_vec_.fit(subj_clean)
        self.body_word_vec_.fit(body_clean)

        if self.mode == "multiview":
            self.body_char_vec_ = TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=self.max_body_char_features,
                min_df=3,
                sublinear_tf=True,
            )
            self.body_char_vec_.fit(body_char)

            eng_vals = self._extract_engineered(X)
            self.imputer_ = SimpleImputer(strategy="median")
            eng_imp = self.imputer_.fit_transform(eng_vals)
            self.scaler_ = MinMaxScaler() if self.non_negative else StandardScaler()
            self.scaler_.fit(eng_imp)

        self.feature_names_ = self._build_feature_names()
        return self

    def transform(self, X: pd.DataFrame) -> sparse.csr_matrix:
        subj_clean, body_clean, body_char = self._prepare_texts(X)
        blocks = [
            self.subj_vec_.transform(subj_clean),
            self.body_word_vec_.transform(body_clean),
        ]
        if self.mode == "multiview":
            blocks.append(self.body_char_vec_.transform(body_char))
            eng_vals = self._extract_engineered(X)
            eng_imp = self.imputer_.transform(eng_vals)
            eng_scaled = self.scaler_.transform(eng_imp)
            if self.non_negative:
                eng_scaled = np.clip(eng_scaled, 0.0, None)
            eng_scaled = eng_scaled * self.engineered_weight
            blocks.append(sparse.csr_matrix(eng_scaled))

        return sparse.hstack(blocks, format="csr")

    def _build_feature_names(self) -> list[str]:
        names = [f"SUBJ::{t}" for t in self.subj_vec_.get_feature_names_out()]
        names += [f"WORD::{t}" for t in self.body_word_vec_.get_feature_names_out()]
        if self.mode == "multiview":
            names += [f"CHAR::{t}" for t in self.body_char_vec_.get_feature_names_out()]
            names += [f"VIEW::{f}" for f in ALL_ENGINEERED_FEATURES]
        return names

    def get_feature_names_out(self) -> list[str]:
        return list(self.feature_names_)


def precompute_stateless_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Precompute purely per-row deterministic text cleaning & 4-view features (zero corpus stats/leakage)."""
    out = df.copy()
    out["_subj_clean"] = [normalize_for_tfidf(str(s or "")) for s in out["subject"]]
    out["_body_clean"] = [normalize_for_tfidf(str(b or "")) for b in out["body_text"]]
    out["_body_char"] = [
        deobfuscate_text(f"{s or ''} {b or ''}").lower()[:4000]
        for s, b in zip(out["subject"], out["body_text"])
    ]
    eng_df = extract_features_dataframe(out)
    for col in ALL_ENGINEERED_FEATURES:
        out[f"_eng_{col}"] = eng_df[col].values
    return out
