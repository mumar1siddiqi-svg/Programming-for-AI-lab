"""Reusable UI styles, preset demo emails, and Plotly visualization builders."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.hero-banner {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 55%, #172554 100%);
    border: 1px solid rgba(59, 130, 246, 0.35);
    border-radius: 16px;
    padding: 1.4rem 1.8rem;
    margin-bottom: 1.2rem;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.25);
}
.hero-title {
    color: #f8fafc;
    font-size: 1.75rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -0.02em;
}
.hero-sub {
    color: #94a3b8;
    font-size: 0.96rem;
    margin-top: 0.35rem;
    margin-bottom: 0;
}

.verdict-spam {
    background: linear-gradient(135deg, rgba(127, 29, 29, 0.92), rgba(185, 28, 28, 0.85));
    border: 1px solid #ef4444;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    color: #fef2f2;
}
.verdict-ham {
    background: linear-gradient(135deg, rgba(6, 78, 59, 0.92), rgba(4, 120, 87, 0.85));
    border: 1px solid #10b981;
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    color: #ecfdf5;
}

.view-card {
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.22);
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    height: 100%;
}
.view-card h4 {
    margin: 0 0 0.4rem 0;
    font-size: 0.98rem;
    font-weight: 700;
}
.lime-box {
    background: #0f172a;
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.28);
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    line-height: 1.7;
    font-size: 0.93rem;
}
.pill-badge {
    display: inline-block;
    padding: 0.18rem 0.6rem;
    border-radius: 999px;
    font-size: 0.76rem;
    font-weight: 700;
    letter-spacing: 0.03em;
}
</style>
"""

DEMO_EMAIL_PRESETS: dict[str, dict[str, Any]] = {
    "Phishing Bank Alert (High Multi-View Risk)": {
        "sender_raw": "Security Alert <alert8842@bank-verify-update.xyz>",
        "reply_to_raw": "collect-creds@mail-drop.top",
        "subject": "URGENT: Your Account Has Been SUSPENDED! Verify Immediately!!!",
        "body_text": (
            "Dear Customer,\n\n"
            "Unauthorized login activity was detected on your banking account. "
            "Your account will be permanently locked within 24 hours unless you confirm your password and billing credentials immediately.\n\n"
            "Click here to verify now: http://192.168.45.22/login/verify?user=8821&token=abc\n"
            "Or visit: http://bit.ly/bank-unlock-now\n\n"
            "Act now to avoid account suspension!"
        ),
        "body_html": (
            "<html><body><p>Dear Customer, verify your account immediately!</p>"
            "<a href='http://192.168.45.22/steal'>https://secure.yourbank.com/login</a>"
            "<form action='http://bank-verify-update.xyz/submit'><input type='password' name='pw'></form>"
            "<span style='display:none'>hidden benign text office meeting schedule</span>"
            "</body></html>"
        ),
        "has_list_unsubscribe": 0,
        "missing_message_id": 1,
    },
    "Prize / Lottery Promotional Spam": {
        "sender_raw": "Global Rewards <promo9912@win-big-bonus.club>",
        "reply_to_raw": "claim-agent@freemail.ru",
        "subject": "CONGRATULATIONS!! You WON $1,000,000 FREE CASH PRIZE!!!",
        "body_text": (
            "CONGRATULATIONS! You have been selected as our exclusive jackpot winner of $1,000,000 USD cash prize!\n"
            "This is a 100% FREE, risk-free guaranteed reward with no obligation. "
            "Limited time offer expires today! Click here immediately to claim your bonus gift: "
            "http://tinyurl.com/claim-million-now\n"
            "Reply with your bank details and phone number right now!"
        ),
        "body_html": "",
        "has_list_unsubscribe": 0,
        "missing_message_id": 1,
    },
    "Obfuscated Adversarial Spam (Leetspeak + Spacing)": {
        "sender_raw": "Special Deals <deals773@discount-zone.biz>",
        "reply_to_raw": "reply@offer-hub.xyz",
        "subject": "U R G E N T: Claim Your FR33 C@SH Pr1z3 Today!",
        "body_text": (
            "Warm regards, you have received a complimentary reward of $5,000!\n"
            "This time-sensitive proposal is gu@r@nt33d. Cl1ck below to collect your b0nus funds promptly:\n"
            "http://bit.ly/get-reward-fast\n\n"
            "Note: Thanks for reviewing the project schedule and meeting notes for Tuesday."
        ),
        "body_html": "",
        "has_list_unsubscribe": 0,
        "missing_message_id": 0,
    },
    "Legitimate University / Work Email (Easy Ham)": {
        "sender_raw": "Dr. Ayesha Khan <ayesha.khan@university.edu>",
        "reply_to_raw": "ayesha.khan@university.edu",
        "subject": "Re: CSC-227(L) Lab Project Presentation Schedule",
        "body_text": (
            "Hi Group 4,\n\n"
            "Thank you for submitting your updated project proposal. Please make sure your GitHub repository "
            "includes the experiment logs, evaluation metrics, and documentation before Friday's lab session.\n\n"
            "We will start demonstrations at 10:30 AM in Lab 3.\n\n"
            "Best regards,\nDr. Ayesha Khan"
        ),
        "body_html": "",
        "has_list_unsubscribe": 0,
        "missing_message_id": 0,
    },
    "Legitimate HTML Tech Newsletter (Hard Ham)": {
        "sender_raw": "Python Weekly Digest <newsletter@pythonweekly.org>",
        "reply_to_raw": "newsletter@pythonweekly.org",
        "subject": "Python Weekly Issue #612: Scikit-Learn 1.9 & Explainable AI Tutorials",
        "body_text": (
            "Welcome to this week's Python engineering digest.\n\n"
            "Featured articles:\n"
            "1. Practical SHAP and LIME workflows for tabular and NLP pipelines - https://pythonweekly.org/articles/shap-nlp\n"
            "2. Understanding Precision-Recall curves for imbalanced classifiers - https://scikit-learn.org/stable/modules/model_evaluation.html\n\n"
            "You are receiving this email because you subscribed on pythonweekly.org."
        ),
        "body_html": (
            "<html><body><h2>Python Weekly Issue #612</h2>"
            "<p>Read our latest tutorials on <a href='https://pythonweekly.org/articles/shap-nlp'>Explainable AI</a> "
            "and <a href='https://scikit-learn.org/stable/'>scikit-learn</a>.</p></body></html>"
        ),
        "has_list_unsubscribe": 1,
        "missing_message_id": 0,
    },
}


def plot_probability_gauge(spam_prob: float, threshold: float) -> go.Figure:
    """Create a sleek threat-score gauge chart."""
    color = "#ef4444" if spam_prob >= threshold else "#10b981"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(spam_prob * 100, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#f8fafc"}},
            title={"text": "Spam Threat Score", "font": {"size": 14, "color": "#cbd5e1"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                "bar": {"color": color},
                "bgcolor": "#1e293b",
                "borderwidth": 1,
                "bordercolor": "#334155",
                "steps": [
                    {"range": [0, threshold * 100], "color": "rgba(16, 185, 129, 0.16)"},
                    {"range": [threshold * 100, 100], "color": "rgba(239, 68, 68, 0.16)"},
                ],
                "threshold": {
                    "line": {"color": "#f59e0b", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100,
                },
            },
        )
    )
    fig.update_layout(
        height=230,
        margin=dict(l=20, r=20, t=40, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#f8fafc"},
    )
    return fig


def plot_multiview_radar(view_scores: dict[str, float]) -> go.Figure:
    """Radar chart visualizing risk intensity across all 4 Email Views."""
    categories = list(view_scores.keys())
    values = list(view_scores.values())
    categories_closed = categories + [categories[0]]
    values_closed = values + [values[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=values_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.28)",
            line=dict(color="#3b82f6", width=2.5),
            marker=dict(size=7, color="#60a5fa"),
            name="View Risk (0-100)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(15, 23, 42, 0.55)",
            radialaxis=dict(visible=True, range=[0, 100], gridcolor="rgba(148,163,184,0.22)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.22)"),
        ),
        showlegend=False,
        height=280,
        margin=dict(l=45, r=45, t=25, b=25),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0", size=12),
    )
    return fig


def plot_local_shap_chart(contributions: list[dict[str, Any]]) -> go.Figure:
    """Horizontal diverging bar chart for local SHAP feature contributions."""
    if not contributions:
        return go.Figure()
    df = pd.DataFrame(contributions).iloc[::-1]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in df["shap_value"]]

    fig = go.Figure(
        go.Bar(
            x=df["shap_value"],
            y=[f"{f}  [{v.split()[0]}]" for f, v in zip(df["feature"], df["view"])],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df["shap_value"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>SHAP Contribution: %{x:+.4f}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1.2)
    fig.update_layout(
        title="Local SHAP Feature Contributions (Red → SPAM | Green → HAM)",
        xaxis_title="SHAP Log-Odds Impact",
        height=390,
        margin=dict(l=10, r=40, t=42, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0"),
    )
    return fig


def plot_lime_weights(word_weights: list[dict[str, Any]]) -> go.Figure:
    """Horizontal bar chart of LIME local token weights."""
    if not word_weights:
        return go.Figure()
    df = pd.DataFrame(word_weights).iloc[::-1]
    colors = ["#ef4444" if v > 0 else "#10b981" for v in df["weight"]]
    fig = go.Figure(
        go.Bar(
            x=df["weight"],
            y=df["word"],
            orientation="h",
            marker_color=colors,
            text=[f"{v:+.3f}" for v in df["weight"]],
            textposition="outside",
        )
    )
    fig.add_vline(x=0, line_color="#94a3b8", line_width=1.2)
    fig.update_layout(
        title="LIME Local Word Weights",
        xaxis_title="Local Perturbation Weight",
        height=350,
        margin=dict(l=10, r=35, t=40, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15, 23, 42, 0.45)",
        font=dict(color="#e2e8f0"),
    )
    return fig


def plot_confusion_matrix_heatmap(tn: int, fp: int, fn: int, tp: int, title: str = "Confusion Matrix") -> go.Figure:
    z = [[tn, fp], [fn, tp]]
    labels = [
        [f"TN: {tn}<br>(Safe Ham)", f"FP: {fp}<br>(False Alarm)"],
        [f"FN: {fn}<br>(Missed Spam)", f"TP: {tp}<br>(Caught Spam)"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted HAM", "Predicted SPAM"],
            y=["Actual HAM", "Actual SPAM"],
            text=labels,
            texttemplate="%{text}",
            textfont={"size": 14, "color": "white"},
            colorscale=[[0, "#1e293b"], [0.5, "#1d4ed8"], [1, "#059669"]],
            showscale=False,
        )
    )
    fig.update_layout(
        title=title,
        height=320,
        margin=dict(l=20, r=20, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_3d_email_space(points: list[dict[str, Any]], color_by: str, title: str) -> go.Figure:
    df = pd.DataFrame(points)
    color_maps = {
        "outcome": {
            "True Positive (Caught Spam)": "#ef4444",
            "True Negative (Safe Ham)": "#10b981",
            "False Positive (False Alarm)": "#f59e0b",
            "False Negative (Missed Spam)": "#a855f7",
        },
        "subset": {
            "easy_ham": "#10b981",
            "hard_ham": "#38bdf8",
            "spam": "#f97316",
            "spam_2": "#ef4444",
        },
    }

    if color_by == "spam_probability":
        fig = px.scatter_3d(
            df,
            x="x",
            y="y",
            z="z",
            color="spam_probability",
            color_continuous_scale="RdYlGn_r",
            hover_data=["subject", "sender_domain", "true_label", "predicted_label", "url_count", "has_html"],
            title=title,
            opacity=0.82,
        )
    else:
        fig = px.scatter_3d(
            df,
            x="x",
            y="y",
            z="z",
            color=color_by,
            color_discrete_map=color_maps.get(color_by, {}),
            hover_data=["subject", "sender_domain", "spam_probability", "url_count", "has_html"],
            title=title,
            opacity=0.82,
        )

    fig.update_traces(marker=dict(size=4.5, line=dict(width=0.3, color="#0f172a")))
    fig.update_layout(
        height=610,
        margin=dict(l=0, r=0, t=45, b=0),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#e2e8f0"),
        scene=dict(
            xaxis=dict(title="PC-1", backgroundcolor="#0f172a", gridcolor="#334155"),
            yaxis=dict(title="PC-2", backgroundcolor="#0f172a", gridcolor="#334155"),
            zaxis=dict(title="PC-3", backgroundcolor="#0f172a", gridcolor="#334155"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01),
    )
    return fig
