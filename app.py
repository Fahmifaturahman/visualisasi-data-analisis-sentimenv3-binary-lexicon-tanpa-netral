"""
===========================================================================
Sistem Analisis Sentimen Konten Dakwah Digital — Kota Bandung
===========================================================================

CARA INSTALASI:
    pip install -r requirements.txt

CARA MENJALANKAN:
    streamlit run app.py
===========================================================================
"""

# --- IMPORTS ---
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
import os
import io
import re
import json
import collections
from pathlib import Path
from wordcloud import WordCloud
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
)

# ---------------------------------------------------------------------------
# SECTION 1: Konfigurasi Halaman
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Analisis Sentimen Dakwah Digital — Bandung",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# SECTION 1B: Konstanta Global
# ---------------------------------------------------------------------------

NAMA_PENELITI = "Fahmi Faturahman"
NIM           = "1222008"

WARNA_SENTIMEN = {
    "Positif": "#10b981",
    "Negatif": "#ef4444",
}

# Warna brand
C_PRIMARY   = "#1e3a5f"   # navy
C_SECONDARY = "#2563eb"   # biru
C_ACCENT    = "#f59e0b"   # amber
C_BG        = "#f8fafc"
C_CARD      = "#ffffff"
C_TEXT      = "#1e293b"
C_MUTED     = "#64748b"

PATH_CSV_KOMENTAR      = "data/hasil_prediksi_lengkap.csv"
PATH_CSV_KOMENTAR_FINAL= "data/dataset_final_komentar.csv"
PATH_CSV_VIDEO         = "data/dataset_final_video.csv"
PATH_CSV_PENCERAMAH    = "data/dataset_final_per_penceramah.csv"
PATH_RINGKASAN         = "data/ringkasan_hasil.json"
PATH_MODEL_NB          = "model/model_naive_bayes.pkl"
PATH_VECTORIZER        = "model/tfidf_vectorizer.pkl"
DIR_EDA_REPORT         = "eda_report"

KOLOM_LABEL           = "sentiment_label"
KOLOM_PREDIKSI        = "label_prediksi"
KOLOM_SPLIT           = "split"
KOLOM_CHANNEL         = "channel_name"
KOLOM_TOPIK           = "topik_utama"
KOLOM_VIDEO_ID        = "video_id"
KOLOM_KOMENTAR_BERSIH = "comment_clean"
KOLOM_KOMENTAR_TEXT   = "comment_text"

KELAS_SENTIMEN = ["Positif", "Negatif"]

# ---------------------------------------------------------------------------
# SECTION 1C: Custom CSS
# ---------------------------------------------------------------------------

def inject_css() -> None:
    st.markdown(
        f"""
        <style>
        /* ═══════════════════════════════════════════════════════
           KEYFRAME ANIMATIONS
        ═══════════════════════════════════════════════════════ */

        /* Slide down + fade — untuk hero banner */
        @keyframes slideDown {{
            from {{ opacity: 0; transform: translateY(-28px); }}
            to   {{ opacity: 1; transform: translateY(0);     }}
        }}

        /* Fade up — untuk card, section, konten */
        @keyframes fadeUp {{
            from {{ opacity: 0; transform: translateY(20px); }}
            to   {{ opacity: 1; transform: translateY(0);    }}
        }}

        /* Fade in saja — untuk elemen ringan */
        @keyframes fadeIn {{
            from {{ opacity: 0; }}
            to   {{ opacity: 1; }}
        }}

        /* Scale in — untuk badge, result box */
        @keyframes scaleIn {{
            from {{ opacity: 0; transform: scale(0.90); }}
            to   {{ opacity: 1; transform: scale(1);    }}
        }}

        /* Shimmer — untuk skeleton loading */
        @keyframes shimmer {{
            0%   {{ background-position: -600px 0; }}
            100% {{ background-position:  600px 0; }}
        }}

        /* Pulse glow — untuk badge akurasi di hero */
        @keyframes pulseGlow {{
            0%, 100% {{ box-shadow: 0 0 0 0 rgba(255,255,255,0.4); }}
            50%       {{ box-shadow: 0 0 0 6px rgba(255,255,255,0); }}
        }}

        /* Bounce arrow — untuk pipeline arrow */
        @keyframes bounceX {{
            0%, 100% {{ transform: translateX(0);   }}
            50%       {{ transform: translateX(5px); }}
        }}

        /* Counter spin — untuk angka KPI (efek visual saja) */
        @keyframes countUp {{
            from {{ opacity: 0; transform: translateY(8px); }}
            to   {{ opacity: 1; transform: translateY(0);   }}
        }}

        /* Slide in dari kiri — untuk sidebar */
        @keyframes slideInLeft {{
            from {{ opacity: 0; transform: translateX(-20px); }}
            to   {{ opacity: 1; transform: translateX(0);     }}
        }}

        /* ═══════════════════════════════════════════════════════
           IMPORT FONT
        ═══════════════════════════════════════════════════════ */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        /* ═══════════════════════════════════════════════════════
           GLOBAL
        ═══════════════════════════════════════════════════════ */
        html, body, [class*="css"] {{
            font-family: 'Inter', sans-serif;
        }}
        .main .block-container {{
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1200px;
            animation: fadeIn 0.4s ease-out;
        }}

        /* Sembunyikan branding Streamlit */
        #MainMenu {{ visibility: hidden; }}
        footer    {{ visibility: hidden; }}
        header    {{ visibility: hidden; }}

        /* ═══════════════════════════════════════════════════════
           SIDEBAR
        ═══════════════════════════════════════════════════════ */
        [data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {C_PRIMARY} 0%, #0f2744 100%);
            animation: slideInLeft 0.35s ease-out;
        }}
        [data-testid="stSidebar"] * {{
            color: #e2e8f0 !important;
        }}
        [data-testid="stSidebarHeader"] {{
            padding-bottom: 0 !important;
            margin-bottom: -8px;
        }}
        [data-testid="stSidebarUserContent"] {{
            padding-top: 0.25rem !important;
        }}
        .st-key-sidebar_nav [data-testid="stPageLink-NavLink"] {{
            border-radius: 8px;
            padding: 8px 12px !important;
            transition: background 0.2s ease, transform 0.15s ease;
        }}
        .st-key-sidebar_nav [data-testid="stPageLink-NavLink"]:hover {{
            background: rgba(255,255,255,0.12) !important;
            transform: translateX(4px);
        }}
        .st-key-sidebar_nav_active [data-testid="stPageLink-NavLink"] {{
            background: rgba(255,255,255,0.18) !important;
            border-left: 3px solid {C_ACCENT};
            padding-left: 9px !important;
            font-weight: 600;
        }}
        .brand-badge {{
            width: 48px;
            height: 48px;
            margin: 0 auto;
            border-radius: 12px;
            background: rgba(255,255,255,0.12);
            border: 1px solid rgba(255,255,255,0.22);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #f8fafc;
        }}
        [data-testid="stSidebar"] hr {{
            border-color: rgba(255,255,255,0.15) !important;
        }}

        /* ═══════════════════════════════════════════════════════
           PAGE HERO BANNER
        ═══════════════════════════════════════════════════════ */
        .page-hero {{
            background: linear-gradient(135deg, {C_PRIMARY} 0%, {C_SECONDARY} 100%);
            border-radius: 16px;
            padding: 36px 40px 32px;
            margin-bottom: 28px;
            color: white;
            animation: slideDown 0.5s cubic-bezier(0.22, 1, 0.36, 1);
            /* Gradient gerak halus */
            background-size: 200% 200%;
        }}
        .page-hero h1 {{
            font-size: 1.9rem;
            font-weight: 800;
            margin: 0 0 8px 0;
            line-height: 1.25;
            color: white !important;
            animation: fadeUp 0.55s ease-out 0.1s both;
        }}
        .page-hero p {{
            font-size: 0.95rem;
            opacity: 0.88;
            margin: 0;
            line-height: 1.6;
            color: #e2e8f0 !important;
            animation: fadeUp 0.55s ease-out 0.2s both;
        }}
        .page-hero .badge-row {{
            display: flex;
            gap: 10px;
            margin-top: 16px;
            flex-wrap: wrap;
            animation: fadeUp 0.55s ease-out 0.3s both;
        }}
        .page-hero .badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            background: rgba(255,255,255,0.16);
            border: 1px solid rgba(255,255,255,0.28);
            border-radius: 20px;
            padding: 5px 14px;
            font-size: 0.8rem;
            font-weight: 500;
            transition: background 0.2s, transform 0.2s;
        }}
        .page-hero .badge:hover {{
            background: rgba(255,255,255,0.28);
            transform: translateY(-2px);
        }}
        /* Badge akurasi — pulse sekali saat muncul */
        .page-hero .badge:last-child {{
            animation: pulseGlow 1.4s ease-out 0.8s 2;
        }}

        /* ═══════════════════════════════════════════════════════
           SECTION HEADING
        ═══════════════════════════════════════════════════════ */
        .section-heading {{
            font-size: 1.1rem;
            font-weight: 700;
            color: {C_TEXT};
            border-left: 4px solid {C_SECONDARY};
            padding-left: 12px;
            margin: 28px 0 16px 0;
            line-height: 1.3;
            animation: fadeUp 0.4s ease-out both;
        }}

        /* ═══════════════════════════════════════════════════════
           KPI CARDS — stagger fade-up per card
        ═══════════════════════════════════════════════════════ */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(4, 1fr);
            gap: 14px;
            margin-bottom: 24px;
        }}
        .kpi-card {{
            background: {C_CARD};
            border-radius: 12px;
            padding: 20px 18px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.08), 0 1px 2px rgba(0,0,0,0.06);
            border: 1px solid #e2e8f0;
            text-align: center;
            /* Stagger dikontrol via nth-child */
            animation: fadeUp 0.5s ease-out both;
            transition: box-shadow 0.25s ease, transform 0.25s ease,
                        border-color 0.25s ease;
        }}
        .kpi-card:hover {{
            box-shadow: 0 8px 24px rgba(0,0,0,0.12);
            transform: translateY(-4px);
            border-color: {C_SECONDARY};
        }}
        /* Stagger delay 4 card pertama */
        .kpi-grid .kpi-card:nth-child(1) {{ animation-delay: 0.05s; }}
        .kpi-grid .kpi-card:nth-child(2) {{ animation-delay: 0.12s; }}
        .kpi-grid .kpi-card:nth-child(3) {{ animation-delay: 0.19s; }}
        .kpi-grid .kpi-card:nth-child(4) {{ animation-delay: 0.26s; }}
        .kpi-card .kpi-icon {{
            width: 40px;
            height: 40px;
            margin: 0 auto 10px;
            border-radius: 10px;
            background: #eff6ff;
            border: 1px solid #dbeafe;
            color: {C_SECONDARY};
            display: flex;
            align-items: center;
            justify-content: center;
        }}
        .kpi-card .kpi-icon.kpi-icon-green {{
            background: #ecfdf5;
            border-color: #a7f3d0;
            color: #10b981;
        }}
        .rank-badge {{
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 5px 12px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 700;
            letter-spacing: 0.02em;
            margin-bottom: 6px;
        }}
        .rank-1 {{
            background: #fef3c7;
            color: #b45309;
            border: 1px solid #fcd34d;
        }}
        .rank-2 {{
            background: #f1f5f9;
            color: #475569;
            border: 1px solid #cbd5e1;
        }}
        .rank-3 {{
            background: #ffedd5;
            color: #9a3412;
            border: 1px solid #fdba74;
        }}
        .kpi-card .kpi-value {{
            font-size: 1.65rem;
            font-weight: 800;
            color: {C_PRIMARY};
            line-height: 1.1;
            animation: countUp 0.5s ease-out both;
        }}
        .kpi-card .kpi-label {{
            font-size: 0.75rem;
            color: {C_MUTED};
            font-weight: 500;
            margin-top: 4px;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        .kpi-card .kpi-delta {{
            font-size: 0.78rem;
            color: {C_SECONDARY};
            font-weight: 600;
            margin-top: 2px;
        }}

        /* ═══════════════════════════════════════════════════════
           PIPELINE CARDS
        ═══════════════════════════════════════════════════════ */
        .pipeline-wrap {{
            display: flex;
            align-items: stretch;
            gap: 0;
            margin-bottom: 8px;
        }}
        .pipeline-step {{
            flex: 1;
            background: {C_CARD};
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 24px 20px;
            text-align: center;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            animation: fadeUp 0.5s ease-out both;
            transition: box-shadow 0.25s, transform 0.25s, border-color 0.25s;
        }}
        .pipeline-step:hover {{
            box-shadow: 0 6px 20px rgba(0,0,0,0.1);
            transform: translateY(-3px);
            border-color: {C_SECONDARY};
        }}
        .pipeline-step:nth-child(1) {{ animation-delay: 0.1s; }}
        .pipeline-step:nth-child(3) {{ animation-delay: 0.2s; }}
        .pipeline-step:nth-child(5) {{ animation-delay: 0.3s; }}
        .pipeline-step .step-num {{
            display: inline-block;
            width: 32px; height: 32px;
            border-radius: 50%;
            background: {C_SECONDARY};
            color: white;
            font-weight: 700;
            font-size: 0.9rem;
            line-height: 32px;
            margin-bottom: 10px;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .pipeline-step:hover .step-num {{
            transform: scale(1.15);
            box-shadow: 0 4px 12px rgba(37,99,235,0.4);
        }}
        .pipeline-step h4 {{
            font-size: 1rem;
            font-weight: 700;
            color: {C_TEXT};
            margin: 0 0 6px 0;
        }}
        .pipeline-step p {{
            font-size: 0.82rem;
            color: {C_MUTED};
            line-height: 1.5;
            margin: 0;
        }}
        .pipeline-arrow {{
            display: flex;
            align-items: center;
            padding: 0 10px;
            font-size: 1.5rem;
            color: {C_MUTED};
            animation: bounceX 1.2s ease-in-out infinite;
        }}

        /* ═══════════════════════════════════════════════════════
           SKELETON LOADING
        ═══════════════════════════════════════════════════════ */
        .skeleton {{
            border-radius: 8px;
            background: linear-gradient(
                90deg,
                #f1f5f9 25%,
                #e2e8f0 50%,
                #f1f5f9 75%
            );
            background-size: 600px 100%;
            animation: shimmer 1.4s infinite linear;
        }}
        .skeleton-text  {{ height: 14px; margin-bottom: 8px; }}
        .skeleton-title {{ height: 22px; width: 60%; margin-bottom: 12px; }}
        .skeleton-card  {{ height: 90px; margin-bottom: 14px; }}

        /* ═══════════════════════════════════════════════════════
           SENTIMENT BADGE
        ═══════════════════════════════════════════════════════ */
        .badge-positif {{
            background: #dcfce7;
            color: #15803d;
            border: 1px solid #86efac;
            padding: 3px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
            display: inline-block;
            animation: scaleIn 0.3s ease-out;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .badge-negatif {{
            background: #fee2e2;
            color: #dc2626;
            border: 1px solid #fca5a5;
            padding: 3px 12px;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.85rem;
            display: inline-block;
            animation: scaleIn 0.3s ease-out;
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        .badge-positif:hover {{
            transform: scale(1.06);
            box-shadow: 0 2px 8px rgba(16,185,129,0.3);
        }}
        .badge-negatif:hover {{
            transform: scale(1.06);
            box-shadow: 0 2px 8px rgba(239,68,68,0.3);
        }}

        /* ═══════════════════════════════════════════════════════
           INFO CARD
        ═══════════════════════════════════════════════════════ */
        .info-card {{
            background: {C_CARD};
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 20px 22px;
            margin-bottom: 16px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            animation: fadeUp 0.45s ease-out both;
            transition: box-shadow 0.25s, border-color 0.25s;
        }}
        .info-card:hover {{
            box-shadow: 0 4px 16px rgba(0,0,0,0.09);
            border-color: #cbd5e1;
        }}

        /* ═══════════════════════════════════════════════════════
           DEMO RESULT BOX
        ═══════════════════════════════════════════════════════ */
        .result-positif {{
            background: linear-gradient(135deg, #f0fdf4 0%, #dcfce7 100%);
            border: 2px solid #10b981;
            border-radius: 14px;
            padding: 22px 24px;
            text-align: center;
            animation: scaleIn 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        }}
        .result-negatif {{
            background: linear-gradient(135deg, #fff1f2 0%, #fee2e2 100%);
            border: 2px solid #ef4444;
            border-radius: 14px;
            padding: 22px 24px;
            text-align: center;
            animation: scaleIn 0.4s cubic-bezier(0.34, 1.56, 0.64, 1);
        }}
        .result-label {{
            font-size: 0.75rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            opacity: 0.7;
            margin-bottom: 6px;
        }}
        .result-sentiment {{
            font-size: 2rem;
            font-weight: 800;
            line-height: 1;
            margin-bottom: 6px;
        }}
        .result-prob {{
            font-size: 1rem;
            font-weight: 600;
            opacity: 0.8;
        }}

        /* ═══════════════════════════════════════════════════════
           PROFILE CARD
        ═══════════════════════════════════════════════════════ */
        .profile-card {{
            background: linear-gradient(135deg, {C_PRIMARY} 0%, {C_SECONDARY} 100%);
            border-radius: 14px;
            padding: 24px 26px;
            color: white;
            margin-bottom: 20px;
            animation: fadeUp 0.5s ease-out both;
            transition: transform 0.25s, box-shadow 0.25s;
        }}
        .profile-card:hover {{
            transform: translateY(-3px);
            box-shadow: 0 10px 32px rgba(30,58,95,0.25);
        }}
        .profile-card h3 {{
            display: flex;
            align-items: center;
            gap: 8px;
            font-size: 1.15rem;
            font-weight: 700;
            margin: 0 0 14px 0;
            color: white !important;
        }}
        .profile-card .stat-row {{
            display: flex;
            gap: 24px;
            flex-wrap: wrap;
        }}
        .profile-card .stat-item {{
            text-align: center;
        }}
        .profile-card .stat-val {{
            font-size: 1.5rem;
            font-weight: 800;
            display: block;
            line-height: 1;
            animation: countUp 0.6s ease-out both;
        }}
        .profile-card .stat-lbl {{
            font-size: 0.72rem;
            opacity: 0.8;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}

        /* ═══════════════════════════════════════════════════════
           FOOTER
        ═══════════════════════════════════════════════════════ */
        .app-footer {{
            text-align: center;
            padding: 24px 0 8px;
            color: {C_MUTED};
            font-size: 0.8rem;
            border-top: 1px solid #e2e8f0;
            margin-top: 48px;
            animation: fadeIn 0.6s ease-out 0.3s both;
        }}

        /* ═══════════════════════════════════════════════════════
           STREAMLIT COMPONENT TWEAKS
        ═══════════════════════════════════════════════════════ */
        [data-testid="metric-container"] {{
            background: {C_CARD};
            border: 1px solid #e2e8f0;
            border-radius: 10px;
            padding: 14px 16px !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.06);
            transition: transform 0.2s, box-shadow 0.2s;
        }}
        [data-testid="metric-container"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 4px 12px rgba(0,0,0,0.1);
        }}
        [data-testid="metric-container"] label {{
            font-size: 0.75rem !important;
            color: {C_MUTED} !important;
            text-transform: uppercase;
            letter-spacing: 0.03em;
        }}
        [data-testid="metric-container"] [data-testid="stMetricValue"] {{
            font-size: 1.45rem !important;
            font-weight: 700 !important;
            color: {C_PRIMARY} !important;
        }}
        div[data-testid="stTabs"] button {{
            font-weight: 600;
            transition: color 0.2s, border-color 0.2s;
        }}
        div[data-testid="stTabs"] button:hover {{
            color: {C_SECONDARY} !important;
        }}
        .stButton > button[kind="primary"] {{
            background: linear-gradient(135deg, {C_SECONDARY} 0%, #1d4ed8 100%);
            border: none;
            border-radius: 8px;
            font-weight: 600;
            padding: 10px 28px;
            transition: transform 0.2s ease, box-shadow 0.2s ease,
                        filter 0.2s ease;
        }}
        .stButton > button[kind="primary"]:hover {{
            transform: translateY(-2px);
            box-shadow: 0 6px 18px rgba(37,99,235,0.45);
            filter: brightness(1.08);
        }}
        .stButton > button[kind="primary"]:active {{
            transform: translateY(0);
            box-shadow: none;
        }}
        .stTextArea textarea {{
            border-radius: 10px;
            border: 1.5px solid #e2e8f0;
            font-size: 0.92rem;
            transition: border-color 0.2s, box-shadow 0.2s;
        }}
        .stTextArea textarea:focus {{
            border-color: {C_SECONDARY};
            box-shadow: 0 0 0 3px rgba(37,99,235,0.1);
        }}
        .stSelectbox > div > div {{
            border-radius: 8px;
            border: 1.5px solid #e2e8f0;
            transition: border-color 0.2s;
        }}
        .stSelectbox > div > div:focus-within {{
            border-color: {C_SECONDARY};
        }}
        .stExpander {{
            border: 1px solid #e2e8f0 !important;
            border-radius: 10px !important;
            transition: box-shadow 0.2s;
        }}
        .stExpander:hover {{
            box-shadow: 0 2px 8px rgba(0,0,0,0.07) !important;
        }}
        /* Dataframe — fade in */
        [data-testid="stDataFrame"] {{
            animation: fadeUp 0.4s ease-out both;
        }}
        /* Image — fade in */
        [data-testid="stImage"] {{
            animation: fadeIn 0.5s ease-out both;
            border-radius: 10px;
            overflow: hidden;
        }}
        /* Plotly chart — fade up */
        .js-plotly-plot {{
            animation: fadeUp 0.45s ease-out both;
        }}
        /* Spinner custom */
        [data-testid="stSpinner"] > div {{
            border-top-color: {C_SECONDARY} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# SECTION 2: Fungsi Cache
# ---------------------------------------------------------------------------

@st.cache_data
def load_data() -> tuple:
    required_files = [PATH_CSV_KOMENTAR, PATH_CSV_VIDEO, PATH_CSV_PENCERAMAH]
    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File tidak ditemukan: {os.path.abspath(path)}")

    df_komentar   = pd.read_csv(PATH_CSV_KOMENTAR)
    df_video      = pd.read_csv(PATH_CSV_VIDEO)
    df_penceramah = pd.read_csv(PATH_CSV_PENCERAMAH)

    if KOLOM_VIDEO_ID not in df_video.columns:
        _raw_path = "data/raw/raw_data_video.csv"
        if os.path.exists(_raw_path):
            try:
                _df_raw = pd.read_csv(
                    _raw_path,
                    usecols=["video_id", "title", "channel_name", "topik_utama"],
                )
                _df_raw_dedup = (
                    _df_raw
                    .sort_values("video_id")
                    .drop_duplicates(subset=["channel_name", "topik_utama", "title"])
                )
                df_video = df_video.merge(
                    _df_raw_dedup[["video_id", "channel_name", "topik_utama", "title"]],
                    on=["channel_name", "topik_utama", "title"],
                    how="left",
                )
            except Exception:
                pass

    return df_komentar, df_video, df_penceramah


@st.cache_data
def load_ringkasan() -> dict:
    if os.path.exists(PATH_RINGKASAN):
        with open(PATH_RINGKASAN, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


@st.cache_resource
def load_model() -> tuple:
    for path in [PATH_MODEL_NB, PATH_VECTORIZER]:
        if not os.path.exists(path):
            raise FileNotFoundError(f"File tidak ditemukan: {os.path.abspath(path)}")
    with open(PATH_MODEL_NB, "rb") as f:
        model_nb = pickle.load(f)
    with open(PATH_VECTORIZER, "rb") as f:
        vectorizer = pickle.load(f)
    return model_nb, vectorizer


@st.cache_resource
def init_sastrawi() -> tuple:
    try:
        from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
        from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    except ImportError as e:
        raise ImportError("PySastrawi tidak terinstall. Jalankan: pip install PySastrawi") from e
    stemmer          = StemmerFactory().create_stemmer()
    stopword_remover = StopWordRemoverFactory().create_stop_word_remover()
    return stemmer, stopword_remover


# ---------------------------------------------------------------------------
# SECTION 3: Preprocessing Pipeline
# ---------------------------------------------------------------------------

def hapus_url(t: str) -> str:
    return re.sub(r'http\S+|www\.\S+', ' ', t)

def hapus_mention(t: str) -> str:
    return re.sub(r'[@#]\w+', ' ', t)

def hapus_emoji(t: str) -> str:
    emoji_pattern = re.compile(
        "[" u"\U0001F600-\U0001F64F" u"\U0001F300-\U0001F5FF"
        u"\U0001F680-\U0001F6FF" u"\U0001F1E0-\U0001F1FF"
        u"\U00002702-\U000027B0" u"\U000024C2-\U0001F251" "]+",
        flags=re.UNICODE,
    )
    return emoji_pattern.sub(' ', t)

def hapus_nonalpha(t: str) -> str:
    return re.sub(r'[^a-zA-Z\s]', ' ', t)

def case_folding(t: str) -> str:
    return t.lower()

def norm_spasi(t: str) -> str:
    return re.sub(r'\s+', ' ', t).strip()

def cleaning_pipeline(teks: str) -> str:
    t = hapus_url(teks)
    t = hapus_mention(t)
    t = hapus_emoji(t)
    t = hapus_nonalpha(t)
    t = case_folding(t)
    t = norm_spasi(t)
    return t


# ---------------------------------------------------------------------------
# SECTION 4: Helper UI
# ---------------------------------------------------------------------------

def get_sentiment_color(sentimen: str) -> str:
    return WARNA_SENTIMEN.get(sentimen, "#64748b")


def badge_html(sentimen: str, probabilitas: float = None) -> str:
    cls = "badge-positif" if sentimen == "Positif" else "badge-negatif"
    teks_prob = f" &nbsp;{probabilitas:.1%}" if probabilitas is not None else ""
    return f'<span class="{cls}">{sentimen}{teks_prob}</span>'


def validasi_input(teks: str) -> bool:
    return bool(teks.strip())


@st.cache_data(show_spinner=False)
def _build_wordcloud_png(teks_gabung: str, judul: str = "", bg: str = "white") -> bytes:
    wc = WordCloud(
        width=900, height=420,
        background_color=bg,
        colormap="viridis" if bg == "white" else "cool",
        max_words=200,
    ).generate(teks_gabung)
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    if judul:
        ax.set_title(judul, fontsize=13, fontweight="bold", pad=10)
    fig.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", bbox_inches="tight", dpi=130)
    plt.close(fig)
    return buf.getvalue()


def _render_wordcloud(teks_gabung: str, judul: str = "", bg: str = "white") -> None:
    if not teks_gabung.strip():
        st.info("Tidak cukup teks untuk membuat word cloud.", icon=":material/info:")
        return
    png_bytes = _build_wordcloud_png(teks_gabung, judul, bg)
    st.image(png_bytes, use_container_width=True)


@st.cache_data(show_spinner=False)
def top_kata(df: pd.DataFrame, sentimen: str = None, n: int = 15) -> pd.DataFrame:
    subset = df if sentimen is None else df[df[KOLOM_LABEL] == sentimen]
    teks = " ".join(subset[KOLOM_KOMENTAR_BERSIH].dropna().astype(str))
    ctr  = collections.Counter(teks.split())
    return pd.DataFrame(ctr.most_common(n), columns=["Kata", "Frekuensi"])


SVG_ICONS = {
    "bar_chart": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
    "message_square": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "book_open": '<path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/><path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "scale": '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "flask": '<path d="M10 2v7.527a2 2 0 0 1-.211.896L4.72 20.55a1 1 0 0 0 .9 1.45h12.76a1 1 0 0 0 .9-1.45l-5.069-10.127A2 2 0 0 1 14 9.527V2"/><path d="M8.5 2h7"/><path d="M7 16h10"/>',
    "check_circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "x_circle": '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "cpu": '<rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "sliders": '<line x1="4" x2="4" y1="21" y2="14"/><line x1="4" x2="4" y1="10" y2="3"/><line x1="12" x2="12" y1="21" y2="12"/><line x1="12" x2="12" y1="8" y2="3"/><line x1="20" x2="20" y1="21" y2="16"/><line x1="20" x2="20" y1="12" y2="3"/><line x1="2" x2="6" y1="14" y2="14"/><line x1="10" x2="14" y1="8" y2="8"/><line x1="18" x2="22" y1="16" y2="16"/>',
    "hash": '<line x1="4" x2="20" y1="9" y2="9"/><line x1="4" x2="20" y1="15" y2="15"/><line x1="10" x2="8" y1="3" y2="21"/><line x1="16" x2="14" y1="3" y2="21"/>',
    "crosshair": '<circle cx="12" cy="12" r="10"/><line x1="22" x2="18" y1="12" y2="12"/><line x1="6" x2="2" y1="12" y2="12"/><line x1="12" x2="12" y1="6" y2="2"/><line x1="12" x2="12" y1="22" y2="18"/>',
    "activity": '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
    "user": '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "graduation": '<path d="M21.42 10.922a1 1 0 0 0-.019-1.838L12.83 5.18a2 2 0 0 0-1.66 0L2.6 9.08a1 1 0 0 0 0 1.832l8.57 3.908a2 2 0 0 0 1.66 0z"/><path d="M22 10v6"/><path d="M6 12.5V16a6 3 0 0 0 12 0v-3.5"/>',
    "award": '<path d="m15.477 12.89 1.515 8.526a.5.5 0 0 1-.81.47l-3.58-2.687a1 1 0 0 0-1.197 0l-3.586 2.686a.5.5 0 0 1-.81-.469l1.514-8.526"/><circle cx="12" cy="8" r="6"/>',
    "folder": '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
    "calendar": '<path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/><path d="M3 10h18"/>',
    "play_circle": '<circle cx="12" cy="12" r="10"/><polygon points="10 8 16 12 10 16 10 8"/>',
    "arrow_left": '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/>',
}


def svg_icon(name: str, size: int = 18, color: str = "currentColor") -> str:
    """Render inline monochrome SVG icon."""
    body = SVG_ICONS.get(name)
    if not body:
        return name
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        f'style="flex-shrink:0;vertical-align:middle;">{body}</svg>'
    )


def section_heading(label: str) -> None:
    st.markdown(f'<div class="section-heading">{label}</div>', unsafe_allow_html=True)


def kpi_card(icon: str, value: str, label: str, delta: str = "", accent: str = "blue") -> str:
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    icon_html = svg_icon(icon, size=20) if icon in SVG_ICONS else icon
    icon_cls = "kpi-icon kpi-icon-green" if accent == "green" else "kpi-icon"
    return f"""
    <div class="kpi-card">
      <div class="{icon_cls}">{icon_html}</div>
      <div class="kpi-value">{value}</div>
      <div class="kpi-label">{label}</div>
      {delta_html}
    </div>"""


def plotly_theme(fig, height: int = 380) -> go.Figure:
    """Apply consistent theme to all plotly figures."""
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=12, color=C_TEXT),
        margin=dict(l=10, r=10, t=36, b=10),
        legend=dict(
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor="#e2e8f0",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(gridcolor="#f1f5f9", zerolinecolor="#e2e8f0")
    fig.update_yaxes(gridcolor="#f1f5f9", zerolinecolor="#e2e8f0")
    return fig


def footer() -> None:
    st.markdown(
        f"""
        <div class="app-footer">
            Sistem Analisis Sentimen Konten Dakwah Digital — Kota Bandung
            &nbsp;|&nbsp; Peneliti: <strong>{NAMA_PENELITI}</strong> &nbsp;|&nbsp; NIM: <strong>{NIM}</strong>
            &nbsp;|&nbsp; Model: Complement Naive Bayes + TF-IDF
        </div>
        """,
        unsafe_allow_html=True,
    )


def skeleton_loading(container=None) -> None:
    """Tampilkan shimmer skeleton saat data sedang dimuat."""
    target = container if container is not None else st
    target.markdown(
        """
        <div style="margin-top:8px;">
          <div class="skeleton skeleton-title"></div>
          <div class="skeleton skeleton-text" style="width:80%;"></div>
          <div class="skeleton skeleton-text" style="width:60%;"></div>
          <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:20px 0;">
            <div class="skeleton skeleton-card"></div>
            <div class="skeleton skeleton-card"></div>
            <div class="skeleton skeleton-card"></div>
            <div class="skeleton skeleton-card"></div>
          </div>
          <div class="skeleton skeleton-card" style="height:200px;"></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _load_data_with_skeleton() -> tuple:
    """Muat dataset utama sambil menampilkan skeleton loading lalu menghapusnya."""
    placeholder = st.empty()
    skeleton_loading(placeholder)
    try:
        return load_data()
    except FileNotFoundError as e:
        st.error(str(e), icon=":material/error:")
        st.stop()
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memuat data: {e}", icon=":material/error:")
        st.stop()
    finally:
        placeholder.empty()


# ---------------------------------------------------------------------------
# SECTION 5: Halaman
# ---------------------------------------------------------------------------

# ------------------------------------------------------------------
# 5.1  page_overview
# ------------------------------------------------------------------
def page_overview() -> None:
    df_komentar, _df_video, _df_penceramah = _load_data_with_skeleton()

    ringkasan         = load_ringkasan()
    total_komentar    = ringkasan.get("total_data", len(df_komentar))
    jumlah_penceramah = df_komentar[KOLOM_CHANNEL].nunique()
    jumlah_topik      = df_komentar[KOLOM_TOPIK].nunique()
    akurasi           = ringkasan.get("accuracy", None)
    akurasi_str       = f"{akurasi:.2%}" if akurasi else "N/A"
    f1                = ringkasan.get("f1_score", None)
    f1_str            = f"{f1:.4f}" if f1 else "N/A"
    data_latih        = ringkasan.get("data_latih", "N/A")
    data_uji          = ringkasan.get("data_uji", "N/A")
    dist_json         = ringkasan.get("distribusi_label", {})
    jml_pos           = dist_json.get("Positif", 0)
    jml_neg           = dist_json.get("Negatif", 0)

    # ── Hero Banner ──
    st.markdown(
        f"""
        <div class="page-hero">
          <h1>Analisis Sentimen Konten Dakwah Digital<br>Kota Bandung</h1>
          <p>
            Visualisasi hasil klasifikasi sentimen komentar YouTube dari penceramah dakwah Islam
            di Kota Bandung menggunakan <strong>Complement Naive Bayes</strong> dengan representasi fitur
            <strong>TF-IDF</strong> dan pelabelan berbasis <strong>Lexicon INSET</strong>.
          </p>
          <div class="badge-row">
            <span class="badge">{svg_icon("user", 14)} {NAMA_PENELITI}</span>
            <span class="badge">{svg_icon("graduation", 14)} NIM {NIM}</span>
            <span class="badge">{svg_icon("cpu", 14)} Complement Naive Bayes</span>
            <span class="badge">{svg_icon("target", 14)} Akurasi {akurasi_str}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── KPI Row 1 ──

    st.markdown(
        f"""
        <div class="kpi-grid">
          {kpi_card("message_square", f"{total_komentar:,}", "Total Komentar Berlabel")}
          {kpi_card("users", str(jumlah_penceramah), "Penceramah")}
          {kpi_card("book_open", str(jumlah_topik), "Topik Dakwah")}
          {kpi_card("target", akurasi_str, "Akurasi Model CNB")}
        </div>
        <div class="kpi-grid">
          {kpi_card("scale", f1_str, "F1-Score (Weighted)")}
          {kpi_card("database", f"{data_latih:,}" if isinstance(data_latih, int) else str(data_latih), "Data Latih (80%)")}
          {kpi_card("flask", f"{data_uji:,}" if isinstance(data_uji, int) else str(data_uji), "Data Uji (20%)")}
          {kpi_card("check_circle", f"{jml_pos:,}", "Komentar Positif", f"{jml_pos/(jml_pos+jml_neg)*100:.1f}%" if (jml_pos+jml_neg)>0 else "", accent="green")}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Pipeline Analisis ──
    section_heading("Pipeline Analisis")
    st.markdown(
        """
        <div class="pipeline-wrap">
          <div class="pipeline-step">
            <div class="step-num">1</div>
            <h4>Scraping Data</h4>
            <p>Pengumpulan komentar YouTube via YouTube Data API v3 untuk penceramah dakwah Kota Bandung</p>
          </div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step">
            <div class="step-num">2</div>
            <h4>Cleaning &amp; EDA</h4>
            <p>Normalisasi teks, penghapusan stopword, stemming Sastrawi, Word2Vec embedding, dan eksplorasi data</p>
          </div>
          <div class="pipeline-arrow">→</div>
          <div class="pipeline-step">
            <div class="step-num">3</div>
            <h4>Labeling &amp; Pemodelan CNB</h4>
            <p>Pelabelan sentimen via Lexicon INSET, pelatihan Complement Naive Bayes dengan TF-IDF, dan evaluasi performa</p>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Distribusi Sentimen ──
    section_heading("Distribusi Sentimen Keseluruhan")

    if dist_json:
        dist_df = pd.DataFrame(list(dist_json.items()), columns=["Sentimen", "Jumlah"])
    else:
        dist_df = df_komentar[KOLOM_LABEL].value_counts().reset_index()
        dist_df.columns = ["Sentimen", "Jumlah"]

    col_bar, col_pie = st.columns(2)
    with col_bar:
        fig_bar = px.bar(
            dist_df, x="Sentimen", y="Jumlah",
            color="Sentimen", color_discrete_map=WARNA_SENTIMEN,
            text="Jumlah",
        )
        fig_bar.update_traces(textposition="outside", textfont_size=13, textfont_color=C_TEXT)
        fig_bar.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah Komentar")
        st.plotly_chart(plotly_theme(fig_bar, 300), use_container_width=True)
    with col_pie:
        total_dist = dist_df["Jumlah"].sum()
        dist_df["pct"] = (dist_df["Jumlah"] / total_dist * 100).round(1)
        dist_df["label_full"] = dist_df.apply(
            lambda r: f"{r['Sentimen']}<br>{r['Jumlah']:,} ({r['pct']}%)", axis=1
        )
        fig_pie = px.pie(
            dist_df, names="Sentimen", values="Jumlah",
            color="Sentimen", color_discrete_map=WARNA_SENTIMEN,
            hole=0.52,
        )
        fig_pie.update_traces(
            texttemplate="<b>%{label}</b><br>%{value:,}<br>(%{percent})",
            textfont_size=11,
        )
        st.plotly_chart(plotly_theme(fig_pie, 300), use_container_width=True)

    footer()


# ------------------------------------------------------------------
# 5.2  page_eda
# ------------------------------------------------------------------
def page_eda() -> None:
    df_komentar, df_video, _df_penceramah = _load_data_with_skeleton()

    # ── Hero ──
    st.markdown(
        """
        <div class="page-hero">
          <h1>EDA Dashboard</h1>
          <p>Eksplorasi data interaktif — distribusi sentimen, pola penceramah, topik dakwah, dan analisis teks.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar Filter ──
    st.sidebar.markdown(
        '<div style="font-size:0.85rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;opacity:0.7;margin-bottom:8px;">Filter Data</div>',
        unsafe_allow_html=True,
    )
    filter_channel = st.sidebar.multiselect(
        "Penceramah", options=sorted(df_komentar[KOLOM_CHANNEL].dropna().unique()),
    )
    filter_topik = st.sidebar.multiselect(
        "Topik", options=sorted(df_komentar[KOLOM_TOPIK].dropna().unique()),
    )
    filter_sentimen = st.sidebar.multiselect(
        "Sentimen", options=KELAS_SENTIMEN, default=KELAS_SENTIMEN,
    )

    df_f = df_komentar.copy()
    if filter_channel:
        df_f = df_f[df_f[KOLOM_CHANNEL].isin(filter_channel)]
    if filter_topik:
        df_f = df_f[df_f[KOLOM_TOPIK].isin(filter_topik)]
    if filter_sentimen:
        df_f = df_f[df_f[KOLOM_LABEL].isin(filter_sentimen)]

    if df_f.empty:
        st.warning("Tidak ada data yang sesuai dengan filter yang dipilih.", icon=":material/warning:")
        return

    st.markdown(
        f'<p style="color:{C_MUTED};font-size:0.85rem;margin-bottom:20px;">'
        f'Menampilkan <strong>{len(df_f):,}</strong> komentar dari <strong>{len(df_komentar):,}</strong> total.</p>',
        unsafe_allow_html=True,
    )

    # ── Sub-navigasi lazy-loaded (hanya bagian aktif yang dieksekusi) ──
    eda_sections = [
        ":material/bar_chart: Sentimen & Penceramah",
        ":material/topic: Topik & Heatmap",
        ":material/text_fields: Analisis Teks",
        ":material/cloud: Word Cloud",
        ":material/image: Grafik Notebook",
    ]
    eda_aktif = st.segmented_control(
        "Bagian EDA",
        options=eda_sections,
        default=eda_sections[0],
        required=True,
        key="eda_section",
        label_visibility="collapsed",
    ) or eda_sections[0]

    # ── Bagian 1: Sentimen & Penceramah ──
    if eda_aktif == eda_sections[0]:
        section_heading("Distribusi Sentimen")
        dist_sent = df_f[KOLOM_LABEL].value_counts().reset_index()
        dist_sent.columns = ["Sentimen", "Jumlah"]
        dist_sent["Persentase"] = (dist_sent["Jumlah"] / dist_sent["Jumlah"].sum() * 100).round(1)
        dist_sent["Teks"] = dist_sent.apply(lambda r: f"{r['Jumlah']:,} ({r['Persentase']}%)", axis=1)

        c1, c2 = st.columns(2)
        with c1:
            fig1 = px.bar(
                dist_sent, x="Sentimen", y="Jumlah",
                color="Sentimen", color_discrete_map=WARNA_SENTIMEN, text="Teks",
            )
            fig1.update_traces(textposition="outside", textfont_size=12)
            fig1.update_layout(showlegend=False, xaxis_title="", yaxis_title="Jumlah")
            st.plotly_chart(plotly_theme(fig1, 320), use_container_width=True)
        with c2:
            fig1b = px.pie(
                dist_sent, names="Sentimen", values="Jumlah",
                color="Sentimen", color_discrete_map=WARNA_SENTIMEN, hole=0.45,
            )
            fig1b.update_traces(texttemplate="<b>%{label}</b><br>%{percent}", textfont_size=12)
            st.plotly_chart(plotly_theme(fig1b, 320), use_container_width=True)

        section_heading("Top 20 Penceramah — Jumlah Komentar")
        top_channel = df_f[KOLOM_CHANNEL].value_counts().head(20).reset_index()
        top_channel.columns = ["Penceramah", "Jumlah"]
        fig2 = px.bar(
            top_channel, x="Jumlah", y="Penceramah",
            orientation="h", text="Jumlah",
            color="Jumlah", color_continuous_scale=["#bfdbfe", C_SECONDARY, C_PRIMARY],
        )
        fig2.update_traces(textposition="outside", textfont_size=10)
        fig2.update_layout(
            yaxis=dict(autorange="reversed"), coloraxis_showscale=False,
            xaxis_title="Jumlah Komentar", yaxis_title="",
        )
        st.plotly_chart(plotly_theme(fig2, max(360, len(top_channel) * 22)), use_container_width=True)

        section_heading("Komposisi Sentimen per Penceramah (Top 15)")
        top15 = df_f[KOLOM_CHANNEL].value_counts().head(15).index.tolist()
        pivot_sent = (
            df_f[df_f[KOLOM_CHANNEL].isin(top15)]
            .groupby([KOLOM_CHANNEL, KOLOM_LABEL])
            .size()
            .reset_index(name="Jumlah")
        )
        fig3 = px.bar(
            pivot_sent, x="Jumlah", y=KOLOM_CHANNEL,
            color=KOLOM_LABEL, color_discrete_map=WARNA_SENTIMEN,
            orientation="h", barmode="stack",
            labels={KOLOM_CHANNEL: "", "Jumlah": "Komentar"},
        )
        fig3.update_layout(yaxis=dict(autorange="reversed"), legend_title="Sentimen")
        st.plotly_chart(plotly_theme(fig3, max(360, len(top15) * 24)), use_container_width=True)

    # ── Bagian 2: Topik & Heatmap ──
    elif eda_aktif == eda_sections[1]:
        section_heading("Distribusi Topik Dakwah")
        dist_topik = df_f[KOLOM_TOPIK].value_counts().reset_index()
        dist_topik.columns = ["Topik", "Jumlah"]

        c_pie, c_bar = st.columns(2)
        with c_pie:
            fig4a = px.pie(
                dist_topik, names="Topik", values="Jumlah",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.3,
            )
            fig4a.update_traces(texttemplate="<b>%{label}</b><br>%{percent}", textfont_size=10)
            st.plotly_chart(plotly_theme(fig4a, 380), use_container_width=True)
        with c_bar:
            fig4b = px.bar(
                dist_topik, x="Jumlah", y="Topik",
                orientation="h", text="Jumlah",
                color="Jumlah", color_continuous_scale=["#e0f2fe", "#0ea5e9", "#0369a1"],
            )
            fig4b.update_traces(textposition="outside", textfont_size=10)
            fig4b.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
            st.plotly_chart(plotly_theme(fig4b, 380), use_container_width=True)

        section_heading("Heatmap Penceramah × Topik")
        pivot_data = (
            df_f.groupby([KOLOM_CHANNEL, KOLOM_TOPIK])
            .size()
            .reset_index(name="jumlah")
        )
        if not pivot_data.empty:
            pivot_matrix = pivot_data.pivot(
                index=KOLOM_CHANNEL, columns=KOLOM_TOPIK, values="jumlah"
            ).fillna(0)
            fig5 = go.Figure(
                go.Heatmap(
                    z=pivot_matrix.values,
                    x=pivot_matrix.columns.tolist(),
                    y=pivot_matrix.index.tolist(),
                    colorscale="Blues",
                    hoverongaps=False,
                    showscale=True,
                )
            )
            fig5.update_layout(
                xaxis_title="Topik", yaxis_title="",
                xaxis=dict(side="bottom"),
            )
            h = max(420, len(pivot_matrix) * 18)
            st.plotly_chart(plotly_theme(fig5, h), use_container_width=True)

    # ── Bagian 3: Analisis Teks ──
    elif eda_aktif == eda_sections[2]:
        section_heading("Top 30 Kata Paling Sering (Komentar Bersih)")
        df_top30 = top_kata(df_f, sentimen=None, n=30)
        if not df_top30.empty:
            fig6 = px.bar(
                df_top30, x="Frekuensi", y="Kata",
                orientation="h", text="Frekuensi",
                color="Frekuensi",
                color_continuous_scale=["#d1fae5", "#10b981", "#065f46"],
            )
            fig6.update_traces(textposition="outside", textfont_size=10)
            fig6.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
            st.plotly_chart(plotly_theme(fig6, 700), use_container_width=True)

        section_heading("Kata Dominan per Sentimen")

        c_pos, c_neg = st.columns(2)
        with c_pos:
            df_pk = top_kata(df_f, "Positif", n=15)
            fig7a = px.bar(
                df_pk, x="Frekuensi", y="Kata",
                orientation="h", text="Frekuensi",
                color_discrete_sequence=["#10b981"],
                title="Top 15 Kata — Sentimen Positif",
            )
            fig7a.update_traces(textposition="outside", textfont_size=10)
            fig7a.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
            st.plotly_chart(plotly_theme(fig7a, 420), use_container_width=True)
        with c_neg:
            df_nk = top_kata(df_f, "Negatif", n=15)
            fig7b = px.bar(
                df_nk, x="Frekuensi", y="Kata",
                orientation="h", text="Frekuensi",
                color_discrete_sequence=["#ef4444"],
                title="Top 15 Kata — Sentimen Negatif",
            )
            fig7b.update_traces(textposition="outside", textfont_size=10)
            fig7b.update_layout(yaxis=dict(autorange="reversed"), showlegend=False)
            st.plotly_chart(plotly_theme(fig7b, 420), use_container_width=True)

    # ── Bagian 4: Word Cloud ──
    elif eda_aktif == eda_sections[3]:
        section_heading("Word Cloud Komentar")
        wc_options = [
            ":material/public: Semua",
            ":material/thumb_up: Positif",
            ":material/thumb_down: Negatif",
        ]
        wc_aktif = st.segmented_control(
            "Filter Word Cloud",
            options=wc_options,
            default=wc_options[0],
            required=True,
            key="eda_wc_section",
            label_visibility="collapsed",
        ) or wc_options[0]

        if wc_aktif == wc_options[0]:
            teks = " ".join(df_f[KOLOM_KOMENTAR_BERSIH].dropna().astype(str))
            _render_wordcloud(teks, "Semua Sentimen")
        elif wc_aktif == wc_options[1]:
            teks = " ".join(df_f[df_f[KOLOM_LABEL] == "Positif"][KOLOM_KOMENTAR_BERSIH].dropna().astype(str))
            _render_wordcloud(teks, "Komentar Positif")
        else:
            teks = " ".join(df_f[df_f[KOLOM_LABEL] == "Negatif"][KOLOM_KOMENTAR_BERSIH].dropna().astype(str))
            _render_wordcloud(teks, "Komentar Negatif")

    # ── Bagian 5: Grafik Notebook ──
    elif eda_aktif == eda_sections[4]:
        png_files = sorted(Path(DIR_EDA_REPORT).glob("*.png")) if Path(DIR_EDA_REPORT).exists() else []
        if png_files:
            section_heading(f"Grafik dari Notebook ({len(png_files)} file)")
            cols = st.columns(2)
            for i, png in enumerate(png_files):
                with cols[i % 2]:
                    st.image(str(png), caption=png.name, use_container_width=True)
        else:
            st.info("Tidak ada file PNG di folder eda_report/.", icon=":material/info:")

    footer()


# ------------------------------------------------------------------
# 5.3  page_evaluasi
# ------------------------------------------------------------------
def page_evaluasi() -> None:
    df_komentar, _df_video, _df_penceramah = _load_data_with_skeleton()

    ringkasan = load_ringkasan()

    # ── Hero ──
    st.markdown(
        """
        <div class="page-hero">
          <h1>Evaluasi Model</h1>
          <p>Performa Complement Naive Bayes dengan TF-IDF pada dataset komentar YouTube dakwah Kota Bandung.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Ringkasan Model ──
    if ringkasan:
        section_heading("Ringkasan Model")
        st.markdown(
            f"""
            <div class="kpi-grid">
              {kpi_card("cpu", ringkasan.get("model", "CNB"), "Model")}
              {kpi_card("sliders", str(ringkasan.get("alpha", "N/A")), "Alpha (Laplace Smoothing)")}
              {kpi_card("database", f"{ringkasan.get('total_data', 0):,}", "Total Data Berlabel")}
              {kpi_card("hash", f"{ringkasan.get('jumlah_fitur', 5000):,}", "Fitur TF-IDF")}
            </div>
            <div class="kpi-grid">
              {kpi_card("target", f"{ringkasan.get('accuracy', 0):.4f}", "Accuracy")}
              {kpi_card("crosshair", f"{ringkasan.get('precision', 0):.4f}", "Precision (Weighted)")}
              {kpi_card("activity", f"{ringkasan.get('recall', 0):.4f}", "Recall (Weighted)")}
              {kpi_card("scale", f"{ringkasan.get('f1_score', 0):.4f}", "F1-Score (Weighted)")}
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Prep Data Test ──
    df_test = df_komentar[df_komentar[KOLOM_SPLIT] == "test"].copy()
    if df_test.empty:
        st.info("Data split test tidak tersedia.", icon=":material/info:")
        return

    df_test = df_test.dropna(subset=[KOLOM_PREDIKSI])
    df_test = df_test[df_test[KOLOM_LABEL].isin(KELAS_SENTIMEN)]
    df_test = df_test[df_test[KOLOM_PREDIKSI].isin(KELAS_SENTIMEN)]

    if df_test.empty:
        st.info("Data test tidak cukup untuk evaluasi.", icon=":material/info:")
        return

    y_true = df_test[KOLOM_LABEL]
    y_pred = df_test[KOLOM_PREDIKSI]
    cm     = confusion_matrix(y_true, y_pred, labels=KELAS_SENTIMEN)
    cm_norm= cm.astype(float) / cm.sum(axis=1, keepdims=True)

    # ── Confusion Matrix ──
    section_heading("Confusion Matrix")
    cm_col1, cm_col2 = st.columns(2)

    with cm_col1:
        st.caption("**Raw Count**")
        cm_colors = [[f"rgb(219,234,254)", f"rgb(239,68,68)"],
                     [f"rgb(239,68,68)", f"rgb(16,185,129)"]]
        fig_cm = go.Figure(
            go.Heatmap(
                z=cm, x=KELAS_SENTIMEN, y=KELAS_SENTIMEN,
                colorscale="Blues",
                text=cm, texttemplate="<b>%{text}</b>",
                textfont=dict(size=18),
                hoverongaps=False, showscale=False,
            )
        )
        fig_cm.update_layout(
            xaxis=dict(title="Prediksi", side="bottom"),
            yaxis=dict(title="Aktual"),
        )
        st.plotly_chart(plotly_theme(fig_cm, 320), use_container_width=True)

    with cm_col2:
        st.caption("**Normalized (per baris aktual)**")
        fig_cm_n = go.Figure(
            go.Heatmap(
                z=cm_norm, x=KELAS_SENTIMEN, y=KELAS_SENTIMEN,
                colorscale="RdYlGn",
                text=np.round(cm_norm, 3),
                texttemplate="<b>%{text}</b>",
                textfont=dict(size=18),
                hoverongaps=False, showscale=True,
                zmin=0, zmax=1,
            )
        )
        fig_cm_n.update_layout(
            xaxis=dict(title="Prediksi", side="bottom"),
            yaxis=dict(title="Aktual"),
        )
        st.plotly_chart(plotly_theme(fig_cm_n, 320), use_container_width=True)

    # ── Metrik per kelas ──
    section_heading("Metrik Evaluasi")
    accuracy  = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    recall    = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1        = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",          f"{accuracy:.4f}")
    m2.metric("Precision (w.avg)", f"{precision:.4f}")
    m3.metric("Recall (w.avg)",    f"{recall:.4f}")
    m4.metric("F1-Score (w.avg)",  f"{f1:.4f}")

    # ── Classification Report ──
    section_heading("Classification Report per Kelas")
    report_dict = classification_report(
        y_true, y_pred, labels=KELAS_SENTIMEN, output_dict=True, zero_division=0
    )
    df_report = pd.DataFrame(report_dict).T.round(4)
    st.dataframe(
        df_report.style
            .background_gradient(subset=["f1-score"], cmap="Greens")
            .format("{:.4f}", subset=["precision", "recall", "f1-score"]),
        use_container_width=True,
    )

    # ── Grafik dari notebook ──
    png_grafik = [
        "eda_report/grafik_evaluasi_naive_bayes.png",
        "eda_report/grafik_confusion_matrix_normalized.png",
        "eda_report/grafik_distribusi_label.png",
    ]
    existing = [p for p in png_grafik if os.path.exists(p)]
    if existing:
        section_heading("Grafik dari Notebook")
        cols = st.columns(min(len(existing), 2))
        for i, p in enumerate(existing):
            with cols[i % 2]:
                st.image(p, caption=os.path.basename(p), use_container_width=True)

    # ── Tabel Misklasifikasi ──
    section_heading("Tabel Misklasifikasi (Prediksi Salah)")
    df_salah = df_test[df_test[KOLOM_LABEL] != df_test[KOLOM_PREDIKSI]].copy()
    if df_salah.empty:
        st.success("Tidak ada prediksi yang salah pada data test!", icon=":material/check_circle:")
    else:
        kolom_tampil = [
            c for c in [KOLOM_KOMENTAR_TEXT, KOLOM_CHANNEL, KOLOM_TOPIK, KOLOM_LABEL, KOLOM_PREDIKSI]
            if c in df_salah.columns
        ]
        st.dataframe(
            df_salah[kolom_tampil].head(200)
                .style.apply(lambda row: ["background-color:#fef2f2"] * len(row), axis=1),
            use_container_width=True,
        )
        st.caption(f"Menampilkan 200 dari {len(df_salah):,} prediksi salah.")

    footer()


# ------------------------------------------------------------------
# 5.4  page_demo
# ------------------------------------------------------------------
def page_demo() -> None:
    try:
        model_nb, vectorizer = load_model()
        stemmer, stopword_remover = init_sastrawi()
    except (FileNotFoundError, ImportError) as e:
        st.error(str(e), icon=":material/error:")
        st.stop()
    except Exception as e:
        st.error(str(e), icon=":material/error:")
        st.stop()

    # ── Hero ──
    st.markdown(
        """
        <div class="page-hero">
          <h1>Demo Klasifikasi Real-Time</h1>
          <p>Masukkan komentar berbahasa Indonesia tentang konten dakwah, model akan mengklasifikasikan sentimen secara langsung.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    CONTOH = [
        "— Pilih contoh komentar —",
        "Masya Allah ceramahnya sangat menyentuh hati, semoga Allah merahmati ustadz",
        "Penjelasannya mudah dipahami dan sangat bermanfaat untuk kehidupan sehari-hari",
        "Alhamdulillah ilmu yang sangat berharga, terima kasih sudah berbagi",
        "Konten yang sangat informatif dan inspiratif, terus berkarya ustadz",
        "Subhanallah, kajian yang dalam sekali, sangat membuka wawasan saya",
        "Suaranya tidak jelas dan materi yang disampaikan membingungkan",
        "Ceramah ini tidak sesuai dengan ajaran yang benar menurut saya",
        "Sangat mengecewakan, konten seperti ini menyesatkan umat",
    ]

    c_input, c_result = st.columns([3, 2])

    with c_input:
        section_heading("Input Komentar")
        pilihan = st.selectbox("Pilih contoh:", CONTOH)
        teks_default = "" if pilihan == CONTOH[0] else pilihan
        teks_asli = st.text_area(
            "Teks komentar:",
            value=teks_default,
            height=140,
            placeholder="Ketik atau tempel komentar berbahasa Indonesia...",
            label_visibility="collapsed",
        )
        submit = st.button("Klasifikasi Sekarang", type="primary", icon=":material/search:", use_container_width=True)

    with c_result:
        section_heading("Hasil Prediksi")
        result_placeholder = st.empty()
        result_placeholder.markdown(
            '<div class="info-card" style="text-align:center;color:#94a3b8;padding:40px 20px;">'
            f'<div style="margin-bottom:10px;color:#94a3b8;">{svg_icon("arrow_left", 28)}</div>'
            '<div style="font-size:0.9rem;">Masukkan komentar dan klik Klasifikasi</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    if submit:
        if not validasi_input(teks_asli):
            st.warning("Input tidak boleh kosong.", icon=":material/warning:")
            return

        with st.spinner("Menganalisis..."):
            teks_bersih = cleaning_pipeline(teks_asli)
            teks_nostop = stopword_remover.remove(teks_bersih)
            teks_stem   = stemmer.stem(teks_nostop)
            fitur_tfidf = vectorizer.transform([teks_stem])
            label_pred  = model_nb.predict(fitur_tfidf)[0]
            proba       = model_nb.predict_proba(fitur_tfidf)[0]
            kelas_nb    = model_nb.classes_
            prob_max    = float(max(proba))

        is_pos  = label_pred == "Positif"
        res_cls = "result-positif" if is_pos else "result-negatif"
        res_col = "#10b981" if is_pos else "#ef4444"
        res_ico = svg_icon("check_circle" if is_pos else "x_circle", 15, res_col)
        res_msg = "Apresiasi, pujian, atau dukungan terhadap konten dakwah." if is_pos else \
                  "Kritik, ketidaksetujuan, atau komentar tidak mendukung."

        with c_result:
            result_placeholder.markdown(
                f"""
                <div class="{res_cls}">
                  <div class="result-label" style="display:inline-flex;align-items:center;gap:6px;">{res_ico} Prediksi Sentimen</div>
                  <div class="result-sentiment" style="color:{res_col};">{label_pred}</div>
                  <div class="result-prob">Keyakinan: {prob_max:.1%}</div>
                  <div style="font-size:0.78rem;margin-top:10px;opacity:0.75;">{res_msg}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        # ── Probabilitas chart ──
        section_heading("Probabilitas per Kelas")
        df_proba = pd.DataFrame({"Kelas": kelas_nb, "Probabilitas": proba})
        fig_proba = px.bar(
            df_proba, x="Kelas", y="Probabilitas",
            color="Kelas", color_discrete_map=WARNA_SENTIMEN,
            text=df_proba["Probabilitas"].apply(lambda p: f"{p:.1%}"),
            range_y=[0, 1],
        )
        fig_proba.update_traces(textposition="outside", textfont_size=14)
        fig_proba.update_layout(showlegend=False, xaxis_title="", yaxis_title="Probabilitas")
        st.plotly_chart(plotly_theme(fig_proba, 280), use_container_width=True)

        # ── Preprocessing steps ──
        section_heading("Langkah Preprocessing")
        steps = [
            ("1. Teks Asli", teks_asli),
            ("2. Setelah Cleaning (hapus URL, mention, emoji, non-alpha, lowercase)", teks_bersih),
            ("3. Setelah Stopword Removal (Sastrawi)", teks_nostop),
            ("4. Setelah Stemming (Sastrawi)", teks_stem),
        ]
        for step_label, step_text in steps:
            with st.expander(step_label):
                st.code(step_text, language=None)

    footer()


# ------------------------------------------------------------------
# 5.5  page_pencarian
# ------------------------------------------------------------------
def page_pencarian() -> None:
    df_komentar, df_video, df_penceramah = _load_data_with_skeleton()

    # ── Hero ──
    st.markdown(
        """
        <div class="page-hero">
          <h1>Pencarian Penceramah &amp; Video</h1>
          <p>Jelajahi profil sentimen setiap penceramah, lihat distribusi komentar, dan detail tiap video.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    daftar_penceramah = (
        sorted(df_penceramah[KOLOM_CHANNEL].dropna().unique())
        if KOLOM_CHANNEL in df_penceramah.columns
        else sorted(df_komentar[KOLOM_CHANNEL].dropna().unique())
    )

    if not daftar_penceramah:
        st.warning("Tidak ada data penceramah.", icon=":material/warning:")
        return

    penceramah_dipilih = st.selectbox("Pilih Penceramah:", options=daftar_penceramah)

    # ── Data penceramah ──
    df_kom_p = df_komentar[df_komentar[KOLOM_CHANNEL] == penceramah_dipilih]
    df_vid_p = df_video[df_video[KOLOM_CHANNEL] == penceramah_dipilih].copy()
    row_p    = df_penceramah[df_penceramah[KOLOM_CHANNEL] == penceramah_dipilih]

    total_k  = int(row_p["total_komentar"].values[0]) if "total_komentar" in row_p.columns and not row_p.empty else len(df_kom_p)
    jml_pos  = int(row_p["jumlah_positif"].values[0]) if "jumlah_positif" in row_p.columns and not row_p.empty else len(df_kom_p[df_kom_p[KOLOM_LABEL] == "Positif"])
    jml_neg  = int(row_p["jumlah_negatif"].values[0]) if "jumlah_negatif" in row_p.columns and not row_p.empty else len(df_kom_p[df_kom_p[KOLOM_LABEL] == "Negatif"])
    pct_pos  = float(row_p["pct_positif"].values[0]) if "pct_positif" in row_p.columns and not row_p.empty else (jml_pos / total_k * 100 if total_k > 0 else 0)
    pct_neg  = float(row_p["pct_negatif"].values[0]) if "pct_negatif" in row_p.columns and not row_p.empty else (jml_neg / total_k * 100 if total_k > 0 else 0)
    dom      = row_p["sentimen_dominan"].values[0] if "sentimen_dominan" in row_p.columns and not row_p.empty else ("Positif" if jml_pos >= jml_neg else "Negatif")

    # ── Profil card ──
    dom_badge = badge_html(str(dom))
    st.markdown(
        f"""
        <div class="profile-card">
          <h3>{svg_icon("user", 18, "#e2e8f0")} {penceramah_dipilih}</h3>
          <div class="stat-row">
            <div class="stat-item">
              <span class="stat-val">{total_k:,}</span>
              <span class="stat-lbl">Total Komentar</span>
            </div>
            <div class="stat-item">
              <span class="stat-val">{len(df_vid_p)}</span>
              <span class="stat-lbl">Video</span>
            </div>
            <div class="stat-item">
              <span class="stat-val" style="color:#a7f3d0;">{jml_pos:,}</span>
              <span class="stat-lbl">Positif ({pct_pos:.1f}%)</span>
            </div>
            <div class="stat-item">
              <span class="stat-val" style="color:#fca5a5;">{jml_neg:,}</span>
              <span class="stat-lbl">Negatif ({pct_neg:.1f}%)</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Donut & bar sentimen
    c_donut, c_bar_vid = st.columns([1, 2])
    with c_donut:
        if jml_pos > 0 or jml_neg > 0:
            fig_d = px.pie(
                pd.DataFrame({"Sentimen": ["Positif", "Negatif"], "Jumlah": [jml_pos, jml_neg]}),
                names="Sentimen", values="Jumlah",
                color="Sentimen", color_discrete_map=WARNA_SENTIMEN, hole=0.55,
            )
            fig_d.update_traces(texttemplate="<b>%{label}</b><br>%{percent}", textfont_size=11)
            st.plotly_chart(plotly_theme(fig_d, 280), use_container_width=True)

    with c_bar_vid:
        if not df_vid_p.empty and "pct_positif" in df_vid_p.columns:
            df_vid_sorted = df_vid_p.dropna(subset=["pct_positif"]).sort_values("pct_positif", ascending=True)
            fig_vb = px.bar(
                df_vid_sorted, x="pct_positif", y="title",
                orientation="h",
                color="pct_positif",
                color_continuous_scale=["#ef4444", "#f59e0b", "#10b981"],
                range_x=[0, 100],
                labels={"pct_positif": "% Positif", "title": ""},
                title="% Sentimen Positif per Video",
            )
            fig_vb.update_layout(coloraxis_showscale=False, yaxis=dict(tickfont=dict(size=9)))
            h = max(280, len(df_vid_sorted) * 22)
            st.plotly_chart(plotly_theme(fig_vb, h), use_container_width=True)

    st.markdown("---")

    # ── Pilih Video ──
    if df_vid_p.empty:
        st.info("Tidak ada data video untuk penceramah ini.", icon=":material/info:")
        footer()
        return

    section_heading("Detail Video")

    # Tabel video
    kolom_v_display = [c for c in [
        "title", KOLOM_TOPIK, "published_at",
        "total_komentar", "Positif", "Negatif",
        "pct_positif", "sentimen_dominan"
    ] if c in df_vid_p.columns]
    with st.expander("Tabel Semua Video Penceramah Ini", icon=":material/table_chart:"):
        st.dataframe(df_vid_p[kolom_v_display].reset_index(drop=True), use_container_width=True)

    label_opts = [
        str(row.get("title", f"Video {i+1}"))
        for i, (_, row) in enumerate(df_vid_p.reset_index(drop=True).iterrows())
    ]
    sel_label = st.selectbox("Pilih Video:", options=label_opts)
    idx_v     = label_opts.index(sel_label)
    row_v     = df_vid_p.reset_index(drop=True).iloc[idx_v]

    video_id    = row_v.get(KOLOM_VIDEO_ID, None)
    judul_v     = row_v.get("title", "N/A")
    topik_v     = row_v.get(KOLOM_TOPIK, "N/A")
    tanggal_v   = row_v.get("published_at", "N/A")
    ringkasan_v = row_v.get("ringkasan_konten", "")
    kesimpulan_v= row_v.get("kesimpulan", "")
    vid_pos     = row_v.get("Positif", None)
    vid_neg     = row_v.get("Negatif", None)
    vid_total   = row_v.get("total_komentar", None)
    vid_pct_pos = row_v.get("pct_positif", None)
    vid_pct_neg = row_v.get("pct_negatif", None)
    vid_dom     = row_v.get("sentimen_dominan", None)

    vid_ok = (
        video_id is not None and
        not (isinstance(video_id, float) and pd.isna(video_id)) and
        str(video_id).strip() != ""
    )

    # Video info card
    yt_link = (
        f'<a href="https://www.youtube.com/watch?v={video_id}" target="_blank" '
        f'style="display:inline-flex;align-items:center;gap:4px;">'
        f'{svg_icon("play_circle", 14)} Tonton di YouTube</a>'
        if vid_ok else ""
    )
    st.markdown(
        f"""
        <div class="info-card">
          <div style="font-size:1.05rem;font-weight:700;color:{C_TEXT};margin-bottom:8px;">{judul_v}</div>
          <div style="font-size:0.83rem;color:{C_MUTED};margin-bottom:10px;display:flex;flex-wrap:wrap;align-items:center;gap:12px;">
            <span style="display:inline-flex;align-items:center;gap:4px;">{svg_icon("folder", 14)} {topik_v}</span>
            <span style="display:inline-flex;align-items:center;gap:4px;">{svg_icon("calendar", 14)} {tanggal_v}</span>
            {yt_link}
          </div>
          {"<p style='font-size:0.85rem;color:" + C_TEXT + ";'><strong>Ringkasan:</strong> " + str(ringkasan_v) + "</p>" if ringkasan_v else ""}
          {"<p style='font-size:0.85rem;color:" + C_TEXT + ";margin-top:4px;'><strong>Kesimpulan:</strong> " + str(kesimpulan_v) + "</p>" if kesimpulan_v else ""}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Metrics video
    if vid_total is not None and not (isinstance(vid_total, float) and pd.isna(vid_total)):
        mv1, mv2, mv3, mv4 = st.columns(4)
        mv1.metric("Total Komentar", f"{int(vid_total):,}")
        if vid_pos is not None and not (isinstance(vid_pos, float) and pd.isna(vid_pos)):
            mv2.metric("Positif", f"{int(vid_pos):,}", f"{vid_pct_pos:.1f}%" if vid_pct_pos else None)
        if vid_neg is not None and not (isinstance(vid_neg, float) and pd.isna(vid_neg)):
            mv3.metric("Negatif", f"{int(vid_neg):,}", f"{vid_pct_neg:.1f}%" if vid_pct_neg else None, delta_color="inverse")
        if vid_dom:
            mv4.metric("Sentimen Dominan", str(vid_dom))

    # Embed YouTube
    if vid_ok:
        st.video(f"https://www.youtube.com/watch?v={video_id}")

    # Komentar
    df_kom_v = (
        df_komentar[df_komentar[KOLOM_VIDEO_ID] == video_id]
        if vid_ok
        else df_komentar[
            (df_komentar[KOLOM_CHANNEL] == penceramah_dipilih) &
            (df_komentar[KOLOM_TOPIK] == topik_v)
        ]
    )

    if df_kom_v.empty:
        st.info("Tidak ada komentar untuk video ini.", icon=":material/info:")
        footer()
        return

    c_pie_v, c_wc_v = st.columns(2)
    with c_pie_v:
        dist_v = df_kom_v[KOLOM_LABEL].value_counts().reset_index()
        dist_v.columns = ["Sentimen", "Jumlah"]
        fig_pv = px.pie(
            dist_v, names="Sentimen", values="Jumlah",
            color="Sentimen", color_discrete_map=WARNA_SENTIMEN, hole=0.45,
        )
        fig_pv.update_traces(texttemplate="<b>%{label}</b><br>%{percent}", textfont_size=12)
        st.plotly_chart(plotly_theme(fig_pv, 280), use_container_width=True)
    with c_wc_v:
        teks_v = " ".join(df_kom_v[KOLOM_KOMENTAR_BERSIH].dropna().astype(str))
        if teks_v.strip():
            _render_wordcloud(teks_v)

    # Sampel komentar
    section_heading("Sampel Komentar per Sentimen")
    for kelas in KELAS_SENTIMEN:
        df_k = df_kom_v[df_kom_v[KOLOM_LABEL] == kelas]
        if df_k.empty:
            continue
        col_k = KOLOM_KOMENTAR_TEXT if KOLOM_KOMENTAR_TEXT in df_k.columns else KOLOM_KOMENTAR_BERSIH
        kelas_icon = ":material/thumb_up:" if kelas == "Positif" else ":material/thumb_down:"
        with st.expander(f"{kelas} — {len(df_k):,} komentar", icon=kelas_icon):
            st.dataframe(
                df_k[[col_k]].head(30).rename(columns={col_k: "Komentar"}),
                use_container_width=True,
            )

    footer()


# ------------------------------------------------------------------
# 5.6  page_ranking_penceramah
# ------------------------------------------------------------------
def _wilson_lower_bound(pos: float, n: float, z: float = 1.96) -> float:
    """Hitung batas bawah Wilson score interval (dalam %) untuk menghindari bias sampel kecil."""
    if n <= 0:
        return 0.0
    p = pos / n
    denom = 1.0 + (z * z) / n
    center = p + (z * z) / (2.0 * n)
    margin = z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)
    return round(float((center - margin) / denom * 100.0), 1)


def page_ranking_penceramah() -> None:
    df_komentar, df_video, df_penceramah = _load_data_with_skeleton()

    # ── Hero ──
    st.markdown(
        """
        <div class="page-hero">
          <h1>Ranking Penceramah</h1>
          <p>Peringkat penceramah berdasarkan persentase komentar positif, skor terbobot Wilson, volume komentar, dan sentimen dominan.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df_penceramah.empty:
        st.warning("Data penceramah tidak tersedia.", icon=":material/warning:")
        return

    df_p_all = df_penceramah.copy()
    if df_p_all.columns[0] in ["", "Unnamed: 0"]:
        df_p_all = df_p_all.drop(columns=[df_p_all.columns[0]])

    if {"jumlah_positif", "total_komentar"}.issubset(df_p_all.columns):
        df_p_all["skor_wilson"] = df_p_all.apply(
            lambda r: _wilson_lower_bound(r["jumlah_positif"], r["total_komentar"]),
            axis=1,
        )

    # ── Kontrol Filter & Metode Ranking (mengatasi bias sampel kecil) ──
    max_kom = int(df_p_all["total_komentar"].max()) if "total_komentar" in df_p_all.columns and not df_p_all.empty else 200
    c_ctrl1, c_ctrl2 = st.columns([1, 1])
    with c_ctrl1:
        min_komentar = st.slider(
            "Minimal jumlah komentar per penceramah:",
            min_value=1,
            max_value=min(200, max_kom),
            value=min(50, max_kom),
            step=5,
            help="Menyaring penceramah dengan sampel terlalu kecil agar persentase tidak bias.",
        )
    with c_ctrl2:
        metode_urut = st.segmented_control(
            "Urutkan peringkat berdasarkan:",
            options=["Persentase Positif (%)", "Skor Wilson 95% (Terbobot)"],
            default="Persentase Positif (%)",
            selection_mode="single",
        )
        if not metode_urut:
            metode_urut = "Persentase Positif (%)"

    df_p = (
        df_p_all[df_p_all["total_komentar"] >= min_komentar].copy()
        if "total_komentar" in df_p_all.columns
        else df_p_all.copy()
    )
    if df_p.empty:
        st.info("Tidak ada penceramah yang memenuhi batas minimal komentar tersebut.", icon=":material/info:")
        footer()
        return

    sort_col = "skor_wilson" if (metode_urut == "Skor Wilson 95% (Terbobot)" and "skor_wilson" in df_p.columns) else "pct_positif"
    sort_cols = [c for c in [sort_col, "total_komentar"] if c in df_p.columns]
    if sort_cols:
        df_p = df_p.sort_values(sort_cols, ascending=[False] * len(sort_cols)).reset_index(drop=True)
        df_p.index += 1

    st.caption(
        f"Menampilkan **{len(df_p)}** dari **{len(df_p_all)}** penceramah dengan minimal **{min_komentar}** komentar berlabel."
    )

    # ── Top 3 highlight ──
    top3 = df_p.head(3)
    rank_classes = ["rank-1", "rank-2", "rank-3"]
    section_heading("Top 3 Penceramah Sentimen Positif Tertinggi")
    cols3 = st.columns(len(top3))
    for i, (_, row) in enumerate(top3.iterrows()):
        with cols3[i]:
            pct = row.get("pct_positif", 0)
            wilson = row.get("skor_wilson", None)
            nama = row.get(KOLOM_CHANNEL, "N/A")
            total = row.get("total_komentar", 0)
            utama_val = wilson if (sort_col == "skor_wilson" and wilson is not None) else pct
            sub_lbl = (
                f"Skor Wilson 95% · {pct:.1f}% positif ({int(total):,} komentar)"
                if (sort_col == "skor_wilson" and wilson is not None)
                else f"Positif dari {int(total):,} komentar"
            )
            st.markdown(
                f"""
                <div class="info-card" style="text-align:center;padding:24px 16px;">
                  <div class="rank-badge {rank_classes[i]}">{svg_icon("award", 14)} Peringkat #{i + 1}</div>
                  <div style="font-weight:700;font-size:0.95rem;color:{C_TEXT};margin:8px 0 4px;">{nama}</div>
                  <div style="font-size:1.8rem;font-weight:800;color:#10b981;">{utama_val:.1f}%</div>
                  <div style="font-size:0.75rem;color:{C_MUTED};">{sub_lbl}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # ── Tabel lengkap ──
    section_heading("Tabel Lengkap Ranking")
    kolom_tampil = [c for c in [
        KOLOM_CHANNEL, "total_komentar", "jumlah_positif", "jumlah_negatif",
        "pct_positif", "pct_negatif", "skor_wilson", "sentimen_dominan"
    ] if c in df_p.columns]

    st.dataframe(
        df_p[kolom_tampil]
            .style.background_gradient(subset=[sort_col] if sort_col in kolom_tampil else [], cmap="Greens")
            .format({c: "{:.1f}%" for c in ["pct_positif", "pct_negatif", "skor_wilson"] if c in kolom_tampil}),
        use_container_width=True,
        height=460,
    )

    # ── Bar chart % positif ──
    if "pct_positif" in df_p.columns:
        section_heading("Persentase Komentar Positif (Top 20 Penceramah)")
        df_top20 = df_p.head(20).copy()
        fig_rank = px.bar(
            df_top20, x="pct_positif", y=KOLOM_CHANNEL,
            orientation="h",
            text=df_top20["pct_positif"].apply(lambda x: f"{x:.1f}%"),
            color="pct_positif",
            color_continuous_scale=["#fca5a5", "#fbbf24", "#34d399"],
            range_x=[0, 100],
            labels={"pct_positif": "% Positif", KOLOM_CHANNEL: ""},
        )
        fig_rank.update_traces(textposition="outside", textfont_size=10)
        fig_rank.update_layout(yaxis=dict(autorange="reversed"), coloraxis_showscale=False)
        st.plotly_chart(plotly_theme(fig_rank, max(400, len(df_top20) * 24)), use_container_width=True)

    # ── Scatter ──
    if "pct_positif" in df_p.columns and "total_komentar" in df_p.columns:
        section_heading("Scatter: Volume Komentar vs Persentase Sentimen Positif")
        fig_sc = px.scatter(
            df_p, x="total_komentar", y="pct_positif",
            text=KOLOM_CHANNEL,
            color="sentimen_dominan" if "sentimen_dominan" in df_p.columns else None,
            color_discrete_map=WARNA_SENTIMEN,
            size="total_komentar",
            size_max=40,
            labels={"total_komentar": "Total Komentar", "pct_positif": "% Positif"},
        )
        fig_sc.update_traces(textposition="top center", textfont_size=9)
        fig_sc.update_layout(legend_title="Sentimen Dominan")
        st.plotly_chart(plotly_theme(fig_sc, 500), use_container_width=True)

    footer()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    inject_css()

    pages = [
        st.Page(page_overview, title="Overview", icon=":material/home:", url_path="overview", default=True),
        st.Page(page_eda, title="EDA Dashboard", icon=":material/bar_chart:", url_path="eda"),
        st.Page(page_evaluasi, title="Evaluasi Model", icon=":material/monitoring:", url_path="evaluasi"),
        st.Page(page_demo, title="Demo Klasifikasi", icon=":material/psychology:", url_path="demo"),
        st.Page(page_pencarian, title="Pencarian Penceramah", icon=":material/person_search:", url_path="pencarian"),
        st.Page(page_ranking_penceramah, title="Ranking Penceramah", icon=":material/leaderboard:", url_path="ranking"),
    ]
    pg = st.navigation(pages, position="hidden")
    ringkasan_sb = load_ringkasan()
    akurasi_sb = f"{ringkasan_sb.get('accuracy', 0.8067):.2%}"

    # ── Sidebar: Brand Header di atas, Navbar di tengah, Filter EDA di bawah ──
    with st.sidebar:
        st.markdown(
            f"""
            <div style="text-align:center;padding:8px 8px 12px;">
              <div class="brand-badge">{svg_icon("bar_chart", 22, "#f8fafc")}</div>
              <div style="font-size:0.88rem;font-weight:700;color:#f8fafc;line-height:1.3;margin-top:8px;">
                Sentimen Dakwah Digital Bandung
              </div>
              <div style="font-size:0.74rem;opacity:0.75;margin-top:3px;">{NAMA_PENELITI} · {NIM}</div>
              <div style="font-size:0.7rem;opacity:0.5;margin-top:5px;">
                CNB · TF-IDF 5K · Akurasi {akurasi_sb}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown('<hr style="border-color:rgba(255,255,255,0.15);margin:4px 0 12px;">', unsafe_allow_html=True)

        with st.container(key="sidebar_nav"):
            for p in pages:
                if p == pg:
                    with st.container(key="sidebar_nav_active"):
                        st.page_link(p, width="stretch")
                else:
                    st.page_link(p, width="stretch")

        st.markdown('<hr style="border-color:rgba(255,255,255,0.15);margin:12px 0;">', unsafe_allow_html=True)

    # ── Route ──
    pg.run()


if __name__ == "__main__":
    main()
else:
    main()
