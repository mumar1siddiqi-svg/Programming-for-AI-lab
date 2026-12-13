"""3D Email Feature Space Projection (TruncatedSVD + PCA) for Visual Intelligence."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD


def compute_3d_projection(
    feature_matrix,
    df_meta: pd.DataFrame,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    random_state: int = 42,
) -> dict:
    """Reduce sparse/dense high-dimensional features to 3D via TruncatedSVD -> PCA."""
    n_samples, n_feats = feature_matrix.shape
    svd_dim = min(30, n_feats - 1, n_samples - 1)
    svd = TruncatedSVD(n_components=svd_dim, random_state=random_state)
    reduced = svd.fit_transform(feature_matrix)

    pca = PCA(n_components=3, random_state=random_state)
    coords = pca.fit_transform(reduced)

    y_pred = (y_prob >= threshold).astype(int)
    outcomes = []
    for yt, yp in zip(y_true, y_pred):
        if yt == 1 and yp == 1:
            outcomes.append("True Positive (Caught Spam)")
        elif yt == 0 and yp == 0:
            outcomes.append("True Negative (Safe Ham)")
        elif yt == 0 and yp == 1:
            outcomes.append("False Positive (False Alarm)")
        else:
            outcomes.append("False Negative (Missed Spam)")

    points = []
    for i in range(n_samples):
        row = df_meta.iloc[i]
        subj = str(row.get("subject") or "(No Subject)")[:75]
        points.append({
            "x": round(float(coords[i, 0]), 4),
            "y": round(float(coords[i, 1]), 4),
            "z": round(float(coords[i, 2]), 4),
            "true_label": "Spam" if int(y_true[i]) == 1 else "Ham",
            "subset": str(row.get("subset") or "unknown"),
            "predicted_label": "Spam" if int(y_pred[i]) == 1 else "Ham",
            "spam_probability": round(float(y_prob[i]), 4),
            "outcome": outcomes[i],
            "subject": subj,
            "sender_domain": str(row.get("sender_domain") or "N/A"),
            "url_count": int(row.get("url_count_raw") or 0),
            "has_html": "Yes" if int(row.get("html_tag_count") or 0) > 0 else "No",
        })

    return {
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "points": points,
    }
