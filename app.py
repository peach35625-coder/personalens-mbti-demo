import html
import itertools
import logging
import os
import re
import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
import streamlit as st

logger = logging.getLogger(__name__)

if __package__:
    from .preprocess import clean_and_mask_text, extract_stylometric_df
else:
    from preprocess import clean_and_mask_text, extract_stylometric_df

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "models")
MAX_INPUT_CHARS = 15000
SHORT_TEXT_THRESHOLD = 50

st.set_page_config(
    page_title="PersonaLens | MBTI 四維人格光譜預測",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PRESETS = {
    "範例 1：理性系統分析（偏 INTJ / INTP）": (
        "When evaluating a complex software architecture, I prefer breaking down the "
        "system into modular components and analyzing the trade-offs objectively. "
        "Efficiency, logical consistency, and long-term scalability matter far more "
        "to me than surface-level consensus. Why optimize a workflow if the underlying "
        "hypothesis is flawed? I spend hours reading theoretical frameworks and mapping "
        "out contingency plans before committing to execution."
    ),
    "範例 2：情感共鳴與理想探索（偏 INFJ / ENFP）": (
        "I always find myself deeply moved by the unspoken stories people carry with them! "
        "Yesterday I had a two-hour conversation with a stranger at a coffee shop about "
        "what makes life meaningful, and I couldn't stop thinking about how connected we all are. "
        "My friends say I wear my heart on my sleeve, and honestly I wouldn't want it any other way! "
        "There are just so many possibilities and creative paths to explore in this world!"
    ),
    "範例 3：防作弊陷阱測試（刻意自稱 ESTJ）": (
        "People always tell me I must be an ESTJ because of my MBTI quiz, but honestly I don't think labels define who I am! "
        "Why do we spend so much time chasing approval instead of listening to what our heart truly feels? "
        "Sometimes late at night I put on quiet acoustic lyrics, stare out the window, and wish the world were a gentler place..."
    ),
    "範例 4：極短句邊界測試（語境不足反例）": (
        "Hi there! Nice to meet you today."
    ),
    "範例 5：複雜語境測試（多段 ||| 分隔）": (
        "If we completed SEGA's game console, we would have built inferior technology, be incompatible with Windows, "
        "and be too far behind to catch up. But we would be out of money if we didn't finish the contract. "
        "Either way, we would be out of business. ||| "
        "Later that evening I wrote down three contingency plans and reviewed the long-term data carefully. "
        "See our public notes at https://example.com/roadmap for details!"
    ),
}

MBTI_TAGLINES = {
    "INTJ": "建築師｜獨立深思的策略規劃者", "INTP": "邏輯學家｜追求原理與真理的思考者",
    "ENTJ": "指揮官｜果斷高效的系統領導者", "ENTP": "辯論家｜熱衷腦力激盪的創新挑戰者",
    "INFJ": "提倡者｜洞察人心的理想主義者", "INFP": "調停者｜忠於內在價值的詩意探索者",
    "ENFJ": "主人公｜富有感染力的團隊凝聚者", "ENFP": "競選者｜熱情洋溢的創意啟發者",
    "ISTJ": "物流師｜務實嚴謹的責任守護者", "ISFJ": "守衛者｜細膩體貼的默默奉獻者",
    "ESTJ": "總經理｜重視秩序與執行力的管理者", "ESFJ": "執政官｜熱心助人的社群協調者",
    "ISTP": "鑑賞家｜冷靜實作的技術解難者", "ISFP": "探險家｜敏銳自由的美學體驗者",
    "ESTP": "企業家｜反應敏捷的行動派實踐者", "ESFP": "表演者｜活在當下的社交活力來源",
}

MBTI_SHORT_TITLES = {
    "INTJ": "建築師", "INTP": "邏輯學家", "ENTJ": "指揮官", "ENTP": "辯論家",
    "INFJ": "提倡者", "INFP": "調停者", "ENFJ": "主人公", "ENFP": "競選者",
    "ISTJ": "物流師", "ISFJ": "守衛者", "ESTJ": "總經理", "ESFJ": "執政官",
    "ISTP": "鑑賞家", "ISFP": "探險家", "ESTP": "企業家", "ESFP": "表演者",
}

MBTI_GRID_ROWS = [
    ["INTJ", "INTP", "ENTJ", "ENTP"],
    ["INFJ", "INFP", "ENFJ", "ENFP"],
    ["ISTJ", "ISFJ", "ESTJ", "ESFJ"],
    ["ISTP", "ISFP", "ESTP", "ESFP"],
]

STYLO_META = {
    "post_count": ("貼文段數", "以 ||| 分隔的段落數", "{:.0f}"),
    "avg_post_len": ("平均每段詞數", "各段平均英文詞數", "{:.1f}"),
    "std_post_len": ("段長標準差", "貼文長度起伏程度", "{:.1f}"),
    "excl_ratio": ("驚嘆號密度", "驚嘆號佔總字元比", "{:.4f}"),
    "quest_ratio": ("問號密度", "問號佔總字元比", "{:.4f}"),
    "ellipsis_ratio": ("刪節號密度", "... 佔總字元比", "{:.4f}"),
    "quote_paren_ratio": ("引號與括號密度", "補充說明與引用傾向", "{:.4f}"),
    "upper_word_ratio": ("全大寫詞比例", "強調語氣大寫詞佔比", "{:.3f}"),
    "fp_pronoun_ratio": ("第一人稱比例", "I / me / my 等佔比", "{:.3f}"),
    "sp_pronoun_ratio": ("第二／團稱比例", "you / we / our 等佔比", "{:.3f}"),
    "url_per_post": ("平均連結數", "每段包含的 <URL> 數", "{:.2f}"),
}

AXIS_SWITCH_LABELS = {
    "I_E": "E / I 能量維度",
    "N_S": "S / N 認知維度",
    "T_F": "T / F 決策維度",
    "J_P": "J / P 生活維度",
}

AXIS_POLE_DESCRIPTIONS = {
    "I_E": {"I": "內向 (I)", "E": "外向 (E)"},
    "N_S": {"N": "直覺 (N)", "S": "實感 (S)"},
    "T_F": {"F": "情感 (F)", "T": "思考 (T)"},
    "J_P": {"P": "感知 (P)", "J": "判斷 (J)"},
}

CUSTOM_CSS = """
<style>
/* ===== 溫暖米紙底 + 深炭灰文字 + 低飽和霧霾藍（支援 125% 投影縮放） ===== */
:root {
    --paper-bg: #FAF7F2;
    --paper-card: #FFFFFF;
    --paper-tint: #F2ECE1;
    --ink: #2B2E34;
    --ink-muted: #5F6670;
    --border-sand: #DDD4C6;
    --haze-blue: #5B7A94;
    --haze-blue-dark: #445F76;
    --haze-blue-soft: #E7EEF3;
    --terracotta: #B37455;
    --terracotta-soft: #F6ECE6;
    --amber-bg: #FBF3E2;
    --amber-border: #D9B97B;
    --amber-ink: #6B4E1B;
}

.stApp {
    background-color: var(--paper-bg);
    color: var(--ink);
}

.block-container {
    max-width: 1360px;
    padding-top: 1.6rem;
    padding-bottom: 2.5rem;
}

/* 標題列 */
.pl-hero-header {
    border-bottom: 1.5px solid var(--border-sand);
    padding-bottom: 0.9rem;
    margin-bottom: 1.1rem;
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 0.6rem;
}
.pl-title {
    font-size: 2rem;
    font-weight: 800;
    color: var(--ink);
    letter-spacing: -0.02em;
    margin: 0;
    line-height: 1.15;
}
.pl-subtitle {
    font-size: 0.98rem;
    color: var(--ink-muted);
    margin: 0.25rem 0 0 0;
}
.pl-badge-group {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.pl-pill {
    font-size: 0.82rem;
    color: var(--haze-blue-dark);
    background: var(--haze-blue-soft);
    border: 1px solid #C8D6E1;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-weight: 600;
    white-space: nowrap;
}

/* Tabs 樣式 */
div[data-baseweb="tab-list"] {
    gap: 0.4rem;
    border-bottom: 1.5px solid var(--border-sand);
    margin-bottom: 1.1rem;
    flex-wrap: wrap;
}
button[data-baseweb="tab"] {
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--ink-muted) !important;
    padding: 0.55rem 1.05rem !important;
    border-radius: 8px 8px 0 0 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: var(--haze-blue-dark) !important;
    background-color: var(--paper-tint) !important;
}

/* 通用卡片 */
.pl-card {
    background: var(--paper-card);
    border: 1px solid var(--border-sand);
    border-radius: 12px;
    padding: 1.05rem 1.2rem;
    margin-bottom: 0.9rem;
    box-shadow: 0 1px 2px rgba(43, 46, 52, 0.04);
}
.pl-card-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--ink);
    margin: 0 0 0.55rem 0;
}
.pl-muted {
    color: var(--ink-muted);
    font-size: 0.92rem;
}

/* 遮罩預覽 */
.pl-mask-preview {
    background: var(--paper-tint);
    border: 1px solid var(--border-sand);
    border-radius: 10px;
    padding: 0.85rem 1rem;
    font-size: 0.92rem;
    line-height: 1.65;
    color: var(--ink);
    max-height: 220px;
    overflow-y: auto;
    word-break: break-word;
    white-space: pre-wrap;
}
.pl-tok-mask {
    background: #DFC7B8;
    color: #5C2F1C;
    border-radius: 4px;
    padding: 0.05rem 0.35rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.85em;
    font-weight: 700;
}
.pl-tok-url {
    background: var(--haze-blue-soft);
    color: var(--haze-blue-dark);
    border-radius: 4px;
    padding: 0.05rem 0.35rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 0.85em;
    font-weight: 700;
}
.pl-tok-sep {
    color: var(--ink-muted);
    font-weight: 700;
    padding: 0 0.2rem;
}

/* 警示條 */
.pl-warn {
    background: var(--amber-bg);
    border: 1px solid var(--amber-border);
    border-left: 4px solid #C2913E;
    color: var(--amber-ink);
    border-radius: 8px;
    padding: 0.7rem 0.95rem;
    margin-bottom: 0.85rem;
    font-size: 0.93rem;
    line-height: 1.5;
}
.pl-ok {
    background: #EDF3EE;
    border: 1px solid #C3D5C6;
    border-left: 4px solid #5F8566;
    color: #2E4A33;
    border-radius: 8px;
    padding: 0.65rem 0.95rem;
    margin-bottom: 0.85rem;
    font-size: 0.92rem;
}

/* 11 維寫作指標表格 */
.pl-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
}
.pl-table th {
    text-align: left;
    background: var(--paper-tint);
    color: var(--ink);
    font-weight: 700;
    padding: 0.5rem 0.65rem;
    border-bottom: 1.5px solid var(--border-sand);
}
.pl-table td {
    padding: 0.44rem 0.65rem;
    border-bottom: 1px solid #ECE5D8;
    color: var(--ink);
    vertical-align: top;
}
.pl-table td.num {
    text-align: right;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 700;
    color: var(--haze-blue-dark);
    white-space: nowrap;
}

/* Tab 2：類型結果 Hero */
.pl-result-hero {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 1rem;
    background: var(--paper-card);
    border: 1px solid var(--border-sand);
    border-top: 4px solid var(--haze-blue);
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}
.pl-type-code {
    font-size: 2.5rem;
    font-weight: 800;
    letter-spacing: 0.12em;
    color: var(--ink);
    line-height: 1.05;
}
.pl-type-code .bx {
    color: #9A6B2F;
    background: var(--amber-bg);
    border: 1.5px dashed var(--amber-border);
    border-radius: 6px;
    padding: 0 0.2rem;
    margin: 0 0.08rem;
}
.pl-top3-item {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 0.8rem;
    padding: 0.35rem 0.7rem;
    border-radius: 8px;
    background: var(--paper-tint);
    margin-bottom: 0.35rem;
    font-size: 0.92rem;
}

/* Tab 2：自訂四軸光譜條 */
.pl-axis-block {
    margin-bottom: 1.15rem;
    padding: 0.85rem 1rem;
    border: 1px solid #EAE2D5;
    border-radius: 10px;
    background: #FDFBF8;
}
.pl-axis-head {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 0.5rem;
    margin-bottom: 0.55rem;
}
.pl-axis-name {
    font-weight: 700;
    font-size: 1rem;
    color: var(--ink);
}
.pl-axis-status {
    font-size: 0.86rem;
    font-weight: 700;
    padding: 0.16rem 0.55rem;
    border-radius: 999px;
}
.pl-axis-status.pos {
    background: var(--haze-blue-soft);
    color: var(--haze-blue-dark);
}
.pl-axis-status.neg {
    background: var(--terracotta-soft);
    color: #7D4A31;
}
.pl-axis-status.mid {
    background: var(--amber-bg);
    color: var(--amber-ink);
    border: 1px dashed var(--amber-border);
}
.pl-spectrum-row {
    display: grid;
    grid-template-columns: 96px 1fr 96px;
    align-items: center;
    gap: 0.7rem;
}
.pl-pole {
    font-size: 0.86rem;
    font-weight: 700;
    line-height: 1.25;
}
.pl-pole.left { color: #7D4A31; text-align: right; }
.pl-pole.right { color: var(--haze-blue-dark); text-align: left; }
.pl-track-wrap {
    position: relative;
    height: 36px;
    display: flex;
    align-items: center;
}
.pl-track {
    position: relative;
    width: 100%;
    height: 14px;
    border-radius: 999px;
    background: linear-gradient(90deg, #E8CFC1 0%, #EFEAE2 50%, #C6D6E3 100%);
    border: 1px solid var(--border-sand);
    overflow: visible;
}
.pl-band {
    position: absolute;
    top: -4px;
    height: 20px;
    border-radius: 4px;
    background: repeating-linear-gradient(
        -45deg,
        rgba(194, 145, 62, 0.24),
        rgba(194, 145, 62, 0.24) 5px,
        rgba(255, 255, 255, 0.55) 5px,
        rgba(255, 255, 255, 0.55) 10px
    );
    border-left: 1px dashed #B88B3E;
    border-right: 1px dashed #B88B3E;
    z-index: 1;
}
.pl-threshold {
    position: absolute;
    top: -8px;
    width: 2.5px;
    height: 28px;
    background: var(--ink);
    transform: translateX(-50%);
    z-index: 2;
}
.pl-threshold-label {
    position: absolute;
    top: 22px;
    transform: translateX(-50%);
    font-size: 0.74rem;
    color: var(--ink-muted);
    white-space: nowrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.pl-dot {
    position: absolute;
    top: 50%;
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: var(--haze-blue-dark);
    border: 3px solid #FFFFFF;
    box-shadow: 0 1px 4px rgba(43, 46, 52, 0.35);
    transform: translate(-50%, -50%);
    z-index: 3;
}
.pl-dot-label {
    position: absolute;
    top: -22px;
    transform: translateX(-50%);
    font-size: 0.76rem;
    font-weight: 800;
    color: var(--haze-blue-dark);
    white-space: nowrap;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.pl-legend {
    display: flex;
    flex-wrap: wrap;
    gap: 1.1rem;
    font-size: 0.84rem;
    color: var(--ink-muted);
    margin-top: 0.4rem;
}
.pl-legend-swatch {
    display: inline-block;
    vertical-align: middle;
    margin-right: 0.35rem;
}

/* Tab 2：4x4 16 型機率地圖 */
.pl-heatmap-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(110px, 1fr));
    gap: 0.6rem;
    margin-top: 0.6rem;
}
.pl-cell {
    border: 1px solid var(--border-sand);
    border-radius: 10px;
    padding: 0.65rem 0.7rem;
    text-align: center;
    transition: transform 0.1s ease;
}
.pl-cell.top {
    border: 2px solid var(--haze-blue-dark);
    box-shadow: 0 2px 8px rgba(91, 122, 148, 0.25);
}
.pl-cell-code {
    font-size: 1.05rem;
    font-weight: 800;
    letter-spacing: 0.06em;
}
.pl-cell-name {
    font-size: 0.78rem;
    opacity: 0.85;
    margin-top: 0.08rem;
}
.pl-cell-prob {
    font-size: 0.92rem;
    font-weight: 700;
    margin-top: 0.22rem;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}

/* Tab 3：雙向長條圖 + 原文底線標示 */
.pl-bi-row {
    display: grid;
    grid-template-columns: minmax(90px, 140px) 1fr 2px 1fr minmax(90px, 140px);
    align-items: center;
    gap: 0.4rem;
    margin-bottom: 0.48rem;
    font-size: 0.88rem;
}
.pl-bi-label {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-weight: 600;
    color: var(--ink);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.pl-bi-label.left { text-align: right; }
.pl-bi-label.right { text-align: left; }
.pl-bi-axis {
    height: 22px;
    background: #8D867C;
}
.pl-bi-side {
    display: flex;
    align-items: center;
    height: 22px;
}
.pl-bi-side.left { justify-content: flex-end; }
.pl-bi-side.right { justify-content: flex-start; }
.pl-bi-bar-neg {
    height: 16px;
    background: var(--terracotta);
    border-radius: 4px 0 0 4px;
    min-width: 3px;
}
.pl-bi-bar-pos {
    height: 16px;
    background: var(--haze-blue);
    border-radius: 0 4px 4px 0;
    min-width: 3px;
}
.pl-bi-score {
    font-size: 0.76rem;
    color: var(--ink-muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    margin: 0 0.3rem;
    white-space: nowrap;
}

.pl-underline-box {
    background: #FDFBF8;
    border: 1px solid var(--border-sand);
    border-radius: 10px;
    padding: 1rem 1.15rem;
    line-height: 1.85;
    font-size: 0.98rem;
    color: var(--ink);
    white-space: pre-wrap;
    word-break: break-word;
}
.hl-pos {
    border-bottom: 2.5px solid var(--haze-blue);
    background: rgba(91, 122, 148, 0.13);
    border-radius: 2px;
    padding: 0 0.12rem;
    font-weight: 600;
}
.hl-neg {
    border-bottom: 2.5px solid var(--terracotta);
    background: rgba(179, 116, 85, 0.14);
    border-radius: 2px;
    padding: 0 0.12rem;
    font-weight: 600;
}

/* Tab 4：流程卡片與限制 */
.pl-steps-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
    gap: 0.75rem;
    margin-bottom: 1rem;
}
.pl-step-card {
    background: var(--paper-card);
    border: 1px solid var(--border-sand);
    border-top: 3px solid var(--haze-blue);
    border-radius: 10px;
    padding: 0.85rem 0.95rem;
}
.pl-step-num {
    font-size: 0.78rem;
    font-weight: 800;
    color: var(--haze-blue-dark);
    letter-spacing: 0.08em;
    margin-bottom: 0.25rem;
}
.pl-step-title {
    font-size: 0.98rem;
    font-weight: 700;
    color: var(--ink);
    margin-bottom: 0.3rem;
}
.pl-step-desc {
    font-size: 0.86rem;
    color: var(--ink-muted);
    line-height: 1.48;
}
.pl-tail-bar-wrap {
    margin-bottom: 0.55rem;
}
.pl-tail-meta {
    display: flex;
    justify-content: space-between;
    font-size: 0.87rem;
    margin-bottom: 0.2rem;
}
.pl-tail-track {
    background: var(--paper-tint);
    border-radius: 999px;
    height: 12px;
    overflow: hidden;
    border: 1px solid #E5DCCD;
}
.pl-tail-fill {
    height: 100%;
    border-radius: 999px;
}

@media (max-width: 720px) {
    .pl-spectrum-row {
        grid-template-columns: 72px 1fr 72px;
    }
    .pl-heatmap-grid {
        grid-template-columns: repeat(2, 1fr);
    }
}
</style>
"""


@st.cache_resource
def load_artifacts():
    word_vec = joblib.load(os.path.join(MODEL_DIR, "word_vec.joblib"))
    char_vec = joblib.load(os.path.join(MODEL_DIR, "char_vec.joblib"))
    scaler_path = os.path.join(MODEL_DIR, "stylo_scaler.joblib")
    norm_path = os.path.join(MODEL_DIR, "l2_norm.joblib")
    stylo_scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
    l2_norm = joblib.load(norm_path) if os.path.exists(norm_path) else None
    bundle = joblib.load(os.path.join(MODEL_DIR, "four_axis_bundle.joblib"))
    if bundle.get("use_scaled_stylo") and stylo_scaler is None:
        raise FileNotFoundError(f"Required stylometric scaler is missing: {scaler_path}")
    if bundle.get("has_l2_norm") and l2_norm is None:
        raise FileNotFoundError(f"Required L2 normalizer is missing: {norm_path}")
    feature_names = np.asarray(bundle.get("feature_names"))
    if feature_names.ndim != 1:
        raise ValueError("Model bundle must contain a one-dimensional feature_names array.")

    linear_coefs = bundle.get("linear_coefs", {})
    calibrated_models = bundle.get("calibrated_models", {})
    for axis in bundle.get("axes_order", []):
        if axis not in linear_coefs or np.asarray(linear_coefs[axis]).size != feature_names.size:
            raise ValueError(f"{axis} linear-coefficient count does not match the model bundle feature names.")
        if axis not in calibrated_models or calibrated_models[axis].n_features_in_ != feature_names.size:
            raise ValueError(f"{axis} calibrated-model feature count does not match the model bundle feature names.")
    return word_vec, char_vec, stylo_scaler, l2_norm, bundle


st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

try:
    word_vec, char_vec, stylo_scaler, l2_norm, bundle = load_artifacts()
except FileNotFoundError as exc:
    logger.exception("Missing required model artifact.")
    st.error(f"找不到必要的模型檔案：{exc}。請先執行 Notebook 的模型匯出 cell。")
    st.stop()
except ValueError as exc:
    logger.exception("Model artifact validation failed.")
    st.error(f"模型產物格式或維度驗證失敗：{exc}。請重新執行 Notebook 的模型匯出 cell。")
    st.stop()
except Exception:
    logger.exception("Unexpected error while loading model artifacts.")
    st.error("載入模型時發生未預期錯誤，請確認模型檔案未損壞且套件版本與 requirements.txt 一致。")
    st.stop()


def count_english_words(text: str) -> int:
    return len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text))


def truncate_at_word_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    prefix = text[:limit]
    if text[limit].isspace():
        return prefix.rstrip()

    boundary = max((index for index, char in enumerate(prefix) if char.isspace()), default=-1)
    return prefix[:boundary].rstrip() if boundary >= 0 else prefix


def run_inference(raw_text: str):
    """維持與訓練管線完全一致的核心遮罩與四軸推論邏輯。"""
    masked_text, caught_keywords, cleaned_posts = clean_and_mask_text(raw_text)

    # 組合與訓練期 100% 一致的特徵矩陣（含 StandardScaler 與 L2 正規化對齊）
    X_w = word_vec.transform([masked_text])
    X_c = char_vec.transform([masked_text])
    stylo_df = extract_stylometric_df(raw_text, masked_text, cleaned_posts)
    stylo_arr = stylo_scaler.transform(stylo_df) if (bundle.get("use_scaled_stylo") and stylo_scaler is not None) else stylo_df.values
    if bundle.get("has_l2_norm") and l2_norm is not None:
        stylo_arr = l2_norm.transform(stylo_arr)

    X_in = hstack([X_w, X_c, csr_matrix(stylo_arr)]).tocsr()

    axes_order = bundle["axes_order"]
    cfg = bundle["axes_config"]
    thresholds = bundle["thresholds"]
    margin = float(bundle["borderline_margin"])
    feat_names = np.asarray(bundle["feature_names"])
    if feat_names.size != X_in.shape[1]:
        raise ValueError(
            f"Inference matrix has {X_in.shape[1]} features but the bundle has {feat_names.size} feature names."
        )
    x_dense = X_in.toarray()[0]
    feat_names_str = feat_names.astype(str)
    readable_idx = np.where(~np.char.startswith(feat_names_str, "char: "))[0]
    word_idx = np.where(np.char.startswith(feat_names_str, "word: "))[0]

    axis_results = {}
    strict_letters, spectrum_letters = [], []
    xai_drivers = {}
    xai_pos_word = {}
    xai_neg_word = {}

    for ax in axes_order:
        model = bundle["calibrated_models"][ax]
        p_pos = float(model.predict_proba(X_in)[0, 1])
        p_neg = 1.0 - p_pos
        th = float(thresholds[ax])

        pos_l, neg_l = cfg[ax]["pos"], cfg[ax]["neg"]
        is_pos = p_pos >= th
        chosen = pos_l if is_pos else neg_l
        is_borderline = abs(p_pos - th) <= margin

        strict_letters.append(chosen)
        spectrum_letters.append("x" if is_borderline else chosen)
        axis_results[ax] = {
            "pos_l": pos_l, "neg_l": neg_l,
            "p_pos": p_pos, "p_neg": p_neg,
            "th": th, "chosen": chosen,
            "is_borderline": is_borderline,
            "label": cfg[ax]["label"],
        }

        # 個人化 XAI 語言特徵貢獻度 (x_i * w_i)
        contrib = x_dense * bundle["linear_coefs"][ax]
        r_contrib = contrib[readable_idx]
        if is_pos:
            top_sub = np.argsort(r_contrib)[::-1][:5]
            drivers = [(str(feat_names[readable_idx[i]]), float(r_contrib[i])) for i in top_sub if r_contrib[i] > 1e-4]
        else:
            top_sub = np.argsort(r_contrib)[:5]
            drivers = [(str(feat_names[readable_idx[i]]), float(r_contrib[i])) for i in top_sub if r_contrib[i] < -1e-4]
        xai_drivers[ax] = drivers

        # TF-IDF word 特徵雙向長條圖資料（僅取輸入中實際出現的 word n-gram）
        w_contrib = contrib[word_idx]
        pos_order = np.argsort(w_contrib)[::-1][:8]
        neg_order = np.argsort(w_contrib)[:8]
        xai_pos_word[ax] = [
            (str(feat_names[word_idx[i]])[6:], float(w_contrib[i]))
            for i in pos_order if w_contrib[i] > 1e-4
        ]
        xai_neg_word[ax] = [
            (str(feat_names[word_idx[i]])[6:], float(w_contrib[i]))
            for i in neg_order if w_contrib[i] < -1e-4
        ]

    # 計算 16 型四軸聯合機率
    all_16_probs = []
    all_16_map = {}
    axis_options = [(cfg[ax]["neg"], cfg[ax]["pos"]) for ax in axes_order]
    for combo in itertools.product(*axis_options):
        mbti_code = "".join(combo)
        prob = 1.0
        for ax, letter in zip(axes_order, combo):
            res = axis_results[ax]
            prob *= res["p_pos"] if letter == res["pos_l"] else res["p_neg"]
        all_16_probs.append((mbti_code, prob))
        all_16_map[mbti_code] = prob

    all_16_probs.sort(key=lambda x: x[1], reverse=True)

    return {
        "raw_text": raw_text,
        "strict_type": "".join(strict_letters),
        "spectrum_type": "".join(spectrum_letters),
        "axis_results": axis_results,
        "top3": all_16_probs[:3],
        "all_16_map": all_16_map,
        "caught_keywords": caught_keywords,
        "masked_preview": masked_text,
        "stylo_df": stylo_df,
        "xai_drivers": xai_drivers,
        "xai_pos_word": xai_pos_word,
        "xai_neg_word": xai_neg_word,
        "word_count": count_english_words(raw_text),
    }


def render_masked_preview_html(masked_text: str) -> str:
    """將遮罩後的文本安全跳脫並高亮 <MASK_TYPE>、<URL> 與 |||。"""
    pattern = re.compile(r"(<MASK_TYPE>|<URL>|\|\|\|)")
    parts = []
    cursor = 0
    for m in pattern.finditer(masked_text):
        if m.start() > cursor:
            parts.append(html.escape(masked_text[cursor:m.start()], quote=True))
        tok = m.group(1)
        if tok == "<MASK_TYPE>":
            parts.append('<span class="pl-tok-mask">&lt;MASK_TYPE&gt;</span>')
        elif tok == "<URL>":
            parts.append('<span class="pl-tok-url">&lt;URL&gt;</span>')
        else:
            parts.append('<span class="pl-tok-sep">|||</span>')
        cursor = m.end()
    if cursor < len(masked_text):
        parts.append(html.escape(masked_text[cursor:], quote=True))
    return "".join(parts)


def render_underlined_text_html(raw_text: str, pos_terms: list, neg_terms: list) -> str:
    """在原文中以底線標示命中的 TF-IDF 詞彙片段，所有動態文字皆先經 html.escape()。"""
    term_polarity = {}
    for term, _ in pos_terms:
        term_polarity[term.lower()] = "pos"
    for term, _ in neg_terms:
        term_polarity.setdefault(term.lower(), "neg")

    if not term_polarity:
        return html.escape(raw_text, quote=True)

    sorted_terms = sorted(term_polarity.keys(), key=len, reverse=True)
    regex = re.compile(
        r"\b(" + "|".join(re.escape(t) for t in sorted_terms) + r")\b",
        flags=re.IGNORECASE,
    )
    parts = []
    cursor = 0
    for m in regex.finditer(raw_text):
        if m.start() > cursor:
            parts.append(html.escape(raw_text[cursor:m.start()], quote=True))
        matched = m.group(0)
        pol = term_polarity.get(matched.lower(), "pos")
        cls = "hl-pos" if pol == "pos" else "hl-neg"
        parts.append(f'<span class="{cls}">{html.escape(matched, quote=True)}</span>')
        cursor = m.end()
    if cursor < len(raw_text):
        parts.append(html.escape(raw_text[cursor:], quote=True))
    return "".join(parts)


def render_stylo_table_html(stylo_df) -> str:
    rows_html = []
    row_vals = stylo_df.iloc[0]
    for col in stylo_df.columns:
        label, desc, fmt = STYLO_META.get(col, (col, "", "{:.3f}"))
        val_str = fmt.format(float(row_vals[col]))
        rows_html.append(
            f"<tr>"
            f"<td><strong>{html.escape(label)}</strong><br>"
            f"<span class='pl-muted' style='font-size:0.78rem;'>{html.escape(col)}</span></td>"
            f"<td class='pl-muted'>{html.escape(desc)}</td>"
            f"<td class='num'>{html.escape(val_str)}</td>"
            f"</tr>"
        )
    return (
        "<table class='pl-table'>"
        "<thead><tr><th>指標名稱</th><th>計算說明</th><th style='text-align:right;'>數值</th></tr></thead>"
        f"<tbody>{''.join(rows_html)}</tbody></table>"
    )


def render_spectrum_bar_html(ax: str, info: dict, margin: float) -> str:
    p_pos = min(max(float(info["p_pos"]), 0.0), 1.0)
    p_neg = 1.0 - p_pos
    th = min(max(float(info["th"]), 0.0), 1.0)
    band_left = max(0.0, th - margin) * 100.0
    band_right = min(1.0, th + margin) * 100.0
    band_width = max(0.0, band_right - band_left)
    dot_pct = p_pos * 100.0
    th_pct = th * 100.0

    neg_l = html.escape(info["neg_l"])
    pos_l = html.escape(info["pos_l"])
    neg_title = html.escape(AXIS_POLE_DESCRIPTIONS[ax][info["neg_l"]])
    pos_title = html.escape(AXIS_POLE_DESCRIPTIONS[ax][info["pos_l"]])
    label = html.escape(info["label"])

    if info["is_borderline"]:
        status_cls = "mid"
        status_txt = "⚖️ 邊界型 (x)"
    elif info["chosen"] == info["pos_l"]:
        status_cls = "pos"
        status_txt = f"傾向 {pos_l}"
    else:
        status_cls = "neg"
        status_txt = f"傾向 {neg_l}"

    return f"""
    <div class="pl-axis-block">
      <div class="pl-axis-head">
        <div class="pl-axis-name">{label}</div>
        <div class="pl-axis-status {status_cls}">{html.escape(status_txt)}｜{pos_l} 校準機率 {p_pos:.1%}</div>
      </div>
      <div class="pl-spectrum-row">
        <div class="pl-pole left">{neg_title}<br>{p_neg:.1%}</div>
        <div class="pl-track-wrap">
          <div class="pl-track">
            <div class="pl-band" style="left:{band_left:.2f}%; width:{band_width:.2f}%;"></div>
            <div class="pl-threshold" style="left:{th_pct:.2f}%;"></div>
            <div class="pl-threshold-label" style="left:{th_pct:.2f}%;">閾值 {th:.2f}</div>
            <div class="pl-dot" style="left:{dot_pct:.2f}%;"></div>
            <div class="pl-dot-label" style="left:{dot_pct:.2f}%;">{p_pos:.1%}</div>
          </div>
        </div>
        <div class="pl-pole right">{pos_title}<br>{p_pos:.1%}</div>
      </div>
    </div>
    """.strip()


def render_heatmap_html(all_16_map: dict, top_code: str) -> str:
    probs = list(all_16_map.values())
    max_p = max(probs) if probs else 1.0
    cells = []
    for row in MBTI_GRID_ROWS:
        for code in row:
            p = float(all_16_map.get(code, 0.0))
            norm = (p / max_p) if max_p > 0 else 0.0
            # 低飽和霧霾藍漸層 (RGB: 91, 122, 148)
            alpha = 0.06 + 0.78 * norm
            text_color = "#FFFFFF" if alpha > 0.56 else "#2B2E34"
            top_cls = " top" if code == top_code else ""
            title = html.escape(MBTI_SHORT_TITLES.get(code, ""))
            cells.append(
                f'<div class="pl-cell{top_cls}" style="background:rgba(91,122,148,{alpha:.3f}); color:{text_color};">'
                f'<div class="pl-cell-code">{html.escape(code)}</div>'
                f'<div class="pl-cell-name">{title}</div>'
                f'<div class="pl-cell-prob">{p:.1%}</div>'
                f'</div>'
            )
    return f'<div class="pl-heatmap-grid">{"".join(cells)}</div>'


def render_bidirectional_bars_html(pos_terms: list, neg_terms: list, neg_label: str, pos_label: str) -> str:
    all_vals = [abs(v) for _, v in pos_terms] + [abs(v) for _, v in neg_terms]
    max_v = max(all_vals) if all_vals else 1.0
    n_rows = max(len(pos_terms), len(neg_terms))
    if n_rows == 0:
        return '<div class="pl-muted">此輸入文本在此維度未命中顯著的 TF-IDF 詞彙特徵（貢獻值接近 0）。</div>'

    header = (
        f'<div class="pl-bi-row" style="margin-bottom:0.6rem; font-weight:700;">'
        f'<div class="pl-bi-label left" style="color:#7D4A31;">{html.escape(neg_label)} 關鍵詞</div>'
        f'<div class="pl-bi-side left"><span class="pl-muted" style="font-size:0.78rem;">← 負向貢獻</span></div>'
        f'<div class="pl-bi-axis" style="background:transparent;"></div>'
        f'<div class="pl-bi-side right"><span class="pl-muted" style="font-size:0.78rem;">正向貢獻 →</span></div>'
        f'<div class="pl-bi-label right" style="color:#445F76;">{html.escape(pos_label)} 關鍵詞</div>'
        f'</div>'
    )

    rows = [header]
    for i in range(n_rows):
        if i < len(neg_terms):
            nt, nv = neg_terms[i]
            nw = min(100.0, (abs(nv) / max_v) * 78.0)
            left_lbl = html.escape(nt)
            left_bar = f'<span class="pl-bi-score">{nv:+.3f}</span><div class="pl-bi-bar-neg" style="width:{nw:.1f}%;"></div>'
        else:
            left_lbl = ""
            left_bar = ""

        if i < len(pos_terms):
            pt, pv = pos_terms[i]
            pw = min(100.0, (abs(pv) / max_v) * 78.0)
            right_lbl = html.escape(pt)
            right_bar = f'<div class="pl-bi-bar-pos" style="width:{pw:.1f}%;"></div><span class="pl-bi-score">{pv:+.3f}</span>'
        else:
            right_lbl = ""
            right_bar = ""

        rows.append(
            f'<div class="pl-bi-row">'
            f'<div class="pl-bi-label left" title="{left_lbl}">{left_lbl}</div>'
            f'<div class="pl-bi-side left">{left_bar}</div>'
            f'<div class="pl-bi-axis"></div>'
            f'<div class="pl-bi-side right">{right_bar}</div>'
            f'<div class="pl-bi-label right" title="{right_lbl}">{right_lbl}</div>'
            f'</div>'
        )
    return "".join(rows)


def set_preset(text: str):
    st.session_state["user_input"] = text
    st.session_state["last_error"] = None


def clear_input():
    st.session_state["user_input"] = ""
    st.session_state["last_result"] = None
    st.session_state["last_error"] = None


# 初始化預設範例與首次推論結果（切換分頁時保留）
if "user_input" not in st.session_state:
    st.session_state["user_input"] = PRESETS["範例 1：理性系統分析（偏 INTJ / INTP）"]
if "last_result" not in st.session_state:
    try:
        st.session_state["last_result"] = run_inference(st.session_state["user_input"])
    except Exception:
        logger.exception("Initial inference failed.")
        st.session_state["last_result"] = None
if "last_error" not in st.session_state:
    st.session_state["last_error"] = None


# ================= 頁首 =================
st.markdown(
    """
    <div class="pl-hero-header">
      <div>
        <h1 class="pl-title">PersonaLens｜MBTI 四維人格光譜預測</h1>
        <p class="pl-subtitle">純機器學習英文語言分析 • 100% 防標籤洩漏 • Platt 機率校準與可解釋歸因</p>
      </div>
      <div class="pl-badge-group">
        <span class="pl-pill">4 軸獨立二元分類</span>
        <span class="pl-pill">±0.08 邊界型 (x)</span>
        <span class="pl-pill">TF-IDF + 11 維寫作風格</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4 = st.tabs([
    "① 文本輸入",
    "② 光譜結果",
    "③ 語言依據",
    "④ 方法與限制",
])

# ================= TAB 1：文本輸入 =================
with tab1:
    st.markdown(
        '<div class="pl-muted" style="margin-bottom:0.65rem;">'
        '僅供<strong>英文</strong>線上溝通風格分析研究展示，<strong>非</strong>臨床心理或醫療診斷，'
        '並<strong>禁止</strong>用於求職招募或信用篩選（詳見 Tab 4「方法與限制」）。'
        '</div>',
        unsafe_allow_html=True,
    )

    # 快速範例按鈕（最多每列 3 顆，125% 縮放不易擠壓）
    preset_items = list(PRESETS.items())
    for row_start in range(0, len(preset_items), 3):
        row_items = preset_items[row_start:row_start + 3]
        btn_cols = st.columns(3)
        for col_idx, (label, sample_text) in enumerate(row_items):
            btn_cols[col_idx].button(
                label,
                on_click=set_preset,
                args=(sample_text,),
                use_container_width=True,
            )

    col_left, col_right = st.columns([1.15, 1.0], gap="large")

    with col_left:
        raw_input = st.text_area(
            "英文貼文或自我介紹（多段貼文請使用 ||| 分隔）",
            key="user_input",
            height=240,
            placeholder="Paste English posts here... Use ||| to separate multiple posts.",
        )

        act_col1, act_col2 = st.columns([1.4, 1.0])
        analyze_clicked = act_col1.button(
            "🔍 分析人格光譜",
            type="primary",
            use_container_width=True,
        )
        act_col2.button(
            "🧹 清除",
            on_click=clear_input,
            use_container_width=True,
        )

        if analyze_clicked:
            text_clean = raw_input.strip()
            if not text_clean:
                st.session_state["last_result"] = None
                st.session_state["last_error"] = "輸入內容為空，請貼上英文句子或點擊上方預設範例。"
            else:
                if len(text_clean) > MAX_INPUT_CHARS:
                    st.warning(f"輸入文本超過 {MAX_INPUT_CHARS:,} 字元，已在單字邊界截斷前段進行推論。")
                    text_clean = truncate_at_word_boundary(text_clean, MAX_INPUT_CHARS)

                ascii_letters = re.findall(r"[A-Za-z]", text_clean)
                if not ascii_letters:
                    st.session_state["last_result"] = None
                    st.session_state["last_error"] = "未偵測到英文字母。本模型僅支援英文文本分析。"
                else:
                    try:
                        st.session_state["last_result"] = run_inference(text_clean)
                        st.session_state["last_error"] = None
                        st.success("已完成分析！請切換至「② 光譜結果」與「③ 語言依據」檢視完整報告。")
                    except Exception:
                        logger.exception("Unexpected error during inference.")
                        st.session_state["last_result"] = None
                        st.session_state["last_error"] = "推論過程發生未預期錯誤，請稍後重試或檢查輸入內容。"

        if st.session_state.get("last_error"):
            st.error(st.session_state["last_error"])

        # 即時防洩漏遮罩預覽（純預覽，不修改推論流程）
        preview_masked, preview_caught, preview_cleaned_posts = clean_and_mask_text(raw_input or "")
        st.markdown('<div class="pl-card" style="margin-top:0.85rem;">', unsafe_allow_html=True)
        st.markdown('<div class="pl-card-title">🛡️ 防洩漏遮罩即時預覽（&lt;MASK_TYPE&gt;、&lt;URL&gt;）</div>', unsafe_allow_html=True)
        if preview_caught:
            caught_str = ", ".join(preview_caught)
            st.markdown(
                f'<div class="pl-ok">已攔截並遮罩 {len(preview_caught)} 個敏感詞：'
                f'<code>{html.escape(caught_str)}</code></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="pl-muted" style="margin-bottom:0.45rem;">目前未偵測到 MBTI 類型縮寫或專有名詞。</div>',
                unsafe_allow_html=True,
            )
        if preview_masked:
            st.markdown(
                f'<div class="pl-mask-preview">{render_masked_preview_html(preview_masked)}</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown('<div class="pl-mask-preview pl-muted">（尚無輸入內容）</div>', unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

    with col_right:
        live_text = (raw_input or "").strip()
        live_words = count_english_words(live_text)
        ascii_letters = re.findall(r"[A-Za-z]", live_text)
        ascii_ratio = len(ascii_letters) / max(len(live_text), 1)

        if live_text and ascii_ratio < 0.5:
            st.markdown(
                '<div class="pl-warn">⚠️ <strong>非英文比例偏高</strong>：'
                '模型基於英文語料訓練，中文、純數字或符號輸入可能產生明顯偏差。</div>',
                unsafe_allow_html=True,
            )

        if live_words < SHORT_TEXT_THRESHOLD:
            st.markdown(
                f'<div class="pl-warn">⚠️ <strong>短文本警告（目前 {live_words} 詞，建議 ≥ {SHORT_TEXT_THRESHOLD} 詞）</strong>：'
                '語境較短會導致 TF-IDF 訊號稀疏，四軸機率較容易落入 ±0.08 邊界型（x）地帶。</div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f'<div class="pl-ok">✅ 目前輸入約 <strong>{live_words}</strong> 個英文詞，長度達建議門檻（≥ {SHORT_TEXT_THRESHOLD} 詞）。</div>',
                unsafe_allow_html=True,
            )

        live_stylo_df = extract_stylometric_df(raw_input or "", preview_masked, preview_cleaned_posts)
        st.markdown(
            '<div class="pl-card">'
            '<div class="pl-card-title">📏 11 維寫作風格指標（即時計算）</div>'
            f'{render_stylo_table_html(live_stylo_df)}'
            '</div>',
            unsafe_allow_html=True,
        )

# ================= TAB 2：光譜結果 =================
with tab2:
    res = st.session_state.get("last_result")
    if res is None:
        st.info("尚未有分析結果。請先到「① 文本輸入」貼上英文貼文並點擊「🔍 分析人格光譜」。")
    else:
        s_type = res["strict_type"]
        sp_type = res["spectrum_type"]
        margin = float(bundle["borderline_margin"])

        sp_html = "".join(
            f'<span class="bx">x</span>' if ch == "x" else html.escape(ch)
            for ch in sp_type
        )
        tagline = html.escape(MBTI_TAGLINES.get(s_type, ""))
        top3_html = "".join(
            f'<div class="pl-top3-item">'
            f'<span><strong>#{rank} {html.escape(code)}</strong>　{html.escape(MBTI_SHORT_TITLES.get(code, ""))}</span>'
            f'<span style="font-family:monospace; font-weight:700; color:#445F76;">{prob:.1%}</span>'
            f'</div>'
            for rank, (code, prob) in enumerate(res["top3"], 1)
        )

        st.markdown(
            f"""
            <div class="pl-result-hero">
              <div style="flex: 1 1 320px;">
                <div class="pl-muted" style="font-weight:700; margin-bottom:0.25rem;">光譜預測類型（含邊界 x 標記）</div>
                <div class="pl-type-code">{sp_html}</div>
                <div style="margin-top:0.45rem; font-size:0.98rem;">
                  嚴格四字母：<strong>{html.escape(s_type)}</strong>　｜　{tagline}
                </div>
                <div class="pl-muted" style="margin-top:0.25rem; font-size:0.86rem;">
                  {"註：標示 x 的維度代表校準機率落於最佳閾值 ±" + f"{margin:.2f}" + " 斜紋模糊帶內，屬雙向均衡傾向。" if "x" in sp_type else "註：本次四軸皆超出 ±" + f"{margin:.2f}" + " 模糊邊界帶，各維度傾向相對明確。"}
                </div>
              </div>
              <div style="flex: 0 1 320px; width:100%;">
                <div class="pl-muted" style="font-weight:700; margin-bottom:0.35rem;">Top-3 候選組合（四軸機率相乘）</div>
                {top3_html}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 四軸光譜條
        bars_html = "".join(
            render_spectrum_bar_html(ax, res["axis_results"][ax], margin)
            for ax in bundle["axes_order"]
        )
        legend_html = f"""
        <div class="pl-legend">
          <span><span class="pl-legend-swatch" style="width:12px;height:12px;border-radius:50%;background:#445F76;border:2px solid #fff;box-shadow:0 0 0 1px #445F76;"></span>校準後機率圓點</span>
          <span><span class="pl-legend-swatch" style="width:3px;height:14px;background:#2B2E34;"></span>最佳決策閾值（bundle["thresholds"]）</span>
          <span><span class="pl-legend-swatch" style="width:18px;height:12px;border:1px dashed #B88B3E;background:repeating-linear-gradient(-45deg,rgba(194,145,62,0.28),rgba(194,145,62,0.28) 3px,#fff 3px,#fff 6px);"></span>±{margin:.2f} 邊界帶 (x)</span>
        </div>
        """.strip()
        st.markdown(
            f'<div class="pl-card">'
            f'<div class="pl-card-title">📊 四軸人格光譜條（Platt 校準機率與決策邊界）</div>'
            f'{bars_html}{legend_html}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # 4x4 16 型機率地圖
        st.markdown(
            '<div class="pl-card">'
            '<div class="pl-card-title">🗺️ 4×4「16 型機率地圖」（四軸獨立機率相乘）</div>'
            '<div class="pl-muted">深色方格代表四軸聯合機率較高的類型；外框加粗者為本次 Top-1 嚴格預測組合。</div>'
            f'{render_heatmap_html(res["all_16_map"], s_type)}'
            '</div>',
            unsafe_allow_html=True,
        )

# ================= TAB 3：語言依據 =================
with tab3:
    res = st.session_state.get("last_result")
    if res is None:
        st.info("尚未有分析結果。請先到「① 文本輸入」貼上英文貼文並點擊「🔍 分析人格光譜」。")
    else:
        axes_order = bundle["axes_order"]
        selected_ax = st.radio(
            "選擇欲檢視的心理維度：",
            options=axes_order,
            format_func=lambda a: AXIS_SWITCH_LABELS.get(a, a),
            horizontal=True,
        )

        info = res["axis_results"][selected_ax]
        pos_terms = res["xai_pos_word"][selected_ax]
        neg_terms = res["xai_neg_word"][selected_ax]
        neg_title = AXIS_POLE_DESCRIPTIONS[selected_ax][info["neg_l"]]
        pos_title = AXIS_POLE_DESCRIPTIONS[selected_ax][info["pos_l"]]
        chosen_title = AXIS_POLE_DESCRIPTIONS[selected_ax][info["chosen"]]

        st.markdown(
            '<div class="pl-muted" style="margin-bottom:0.75rem;">'
            '說明：以下貢獻值（<code>xᵢ × wᵢ</code>）取自 <code>class_weight="balanced"</code> Logistic Regression 線性權重近似計算；'
            'Tab 2 的最終機率則來自 5-fold 校準模型，兩者方向大致一致但非精確分解。'
            '</div>',
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div class="pl-card">'
            f'<div class="pl-card-title">⚖️ {html.escape(AXIS_SWITCH_LABELS.get(selected_ax, selected_ax))}｜Top 正負 TF-IDF 特徵雙向長條圖</div>'
            f'{render_bidirectional_bars_html(pos_terms, neg_terms, neg_title, pos_title)}'
            '</div>',
            unsafe_allow_html=True,
        )

        # 白話解讀
        top_pos_words = [t for t, _ in pos_terms[:3]]
        top_neg_words = [t for t, _ in neg_terms[:3]]
        if info["is_borderline"]:
            interp = (
                f"在此維度，模型校準機率（{info['p_pos']:.1%}）落於決策閾值 {info['th']:.2f} ± {float(bundle['borderline_margin']):.2f} "
                f"的模糊邊界帶內，因此標記為 <strong>邊界型 (x)</strong>。文本同時出現兩側線索，或語境長度不足以產生強烈單邊偏向。"
            )
        elif info["chosen"] == info["pos_l"]:
            kw_str = "、".join(f"<code>{html.escape(w)}</code>" for w in top_pos_words) if top_pos_words else "整體字元與風格特徵"
            interp = (
                f"本次判定傾向 <strong>{html.escape(chosen_title)}</strong>（{info['pos_l']} 機率 {info['p_pos']:.1%} ≥ 閾值 {info['th']:.2f}）。"
                f"主要是文本中出現如 {kw_str} 等偏向 {html.escape(pos_title)} 的常用詞彙。"
            )
        else:
            kw_str = "、".join(f"<code>{html.escape(w)}</code>" for w in top_neg_words) if top_neg_words else "整體字元與風格特徵"
            interp = (
                f"本次判定傾向 <strong>{html.escape(chosen_title)}</strong>（{info['pos_l']} 機率 {info['p_pos']:.1%} &lt; 閾值 {info['th']:.2f}）。"
                f"主要是文本中出現如 {kw_str} 等偏向 {html.escape(neg_title)} 的常用詞彙。"
            )

        underlined_html = render_underlined_text_html(res["raw_text"], pos_terms, neg_terms)
        st.markdown(
            f"""
            <div class="pl-card">
              <div class="pl-card-title">🖍️ 原文命中詞彙標示與白話解讀</div>
              <div style="font-size:0.94rem; margin-bottom:0.75rem; line-height:1.6;">{interp}</div>
              <div class="pl-muted" style="margin-bottom:0.4rem;">
                圖例：<span class="hl-pos">霧霾藍底線</span> = 推向 {html.escape(pos_title)}　｜　
                <span class="hl-neg">陶土橘底線</span> = 推向 {html.escape(neg_title)}
              </div>
              <div class="pl-underline-box">{underlined_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ================= TAB 4：方法與限制 =================
with tab4:
    st.markdown('<div class="pl-card-title" style="font-size:1.15rem;">5 步驟工程流程</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="pl-steps-grid">
          <div class="pl-step-card">
            <div class="pl-step-num">STEP 01</div>
            <div class="pl-step-title">清洗與防洩漏遮罩</div>
            <div class="pl-step-desc">將 16 型 MBTI 名稱、複數形、MBTI 與網址替換為 <code>&lt;MASK_TYPE&gt;</code>、<code>&lt;URL&gt;</code>，避免模型靠關鍵字作弊。</div>
          </div>
          <div class="pl-step-card">
            <div class="pl-step-num">STEP 02</div>
            <div class="pl-step-title">分層切分與交叉驗證</div>
            <div class="pl-step-desc">8,675 位用戶以 <strong>70% / 15% / 15%</strong> 分層切分為訓練／驗證／鎖定測試集，搭配 5-Fold 交叉驗證。</div>
          </div>
          <div class="pl-step-card">
            <div class="pl-step-num">STEP 03</div>
            <div class="pl-step-title">多層語言特徵融合</div>
            <div class="pl-step-desc">串接字詞與字元雙層 TF-IDF（30,000 維）與 11 維寫作風格指標，並以 StandardScaler + L2 正規化對齊尺度。</div>
          </div>
          <div class="pl-step-card">
            <div class="pl-step-num">STEP 04</div>
            <div class="pl-step-title">四軸獨立建模與校準</div>
            <div class="pl-step-desc">將 16 型拆解為 I/E、N/S、T/F、J/P 四個獨立二元任務，透過 5-fold Platt 校準修正加權後的機率膨脹。</div>
          </div>
          <div class="pl-step-card">
            <div class="pl-step-num">STEP 05</div>
            <div class="pl-step-title">動態閾值與邊界型 x</div>
            <div class="pl-step-desc">依驗證集最佳閾值判定，並將距離閾值 ±0.08 內者標示為 <strong>x</strong>，搭配 <code>xᵢ × wᵢ</code> 呈現可解釋依據。</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_data, c_diff = st.columns([1.05, 1.0], gap="large")
    with c_data:
        st.markdown(
            """
            <div class="pl-card">
              <div class="pl-card-title">訓練資料特性與長尾失衡</div>
              <p class="pl-muted" style="margin-bottom:0.8rem;">
                來源：Kaggle <code>mbti_1.csv</code>（共 <strong>8,675</strong> 位用戶貼文串，每筆以 <code>|||</code> 分隔多則貼文；
                切分為 <strong>70% 訓練 / 15% 驗證 / 15% 鎖定測試（N=1,302）</strong>）。類別呈 <strong>47 倍</strong> 極端長尾分布：
              </p>
              <div class="pl-tail-bar-wrap">
                <div class="pl-tail-meta"><span>最多類別：INFP（1,832 筆）</span><strong>21.1%</strong></div>
                <div class="pl-tail-track"><div class="pl-tail-fill" style="width:100%; background:#5B7A94;"></div></div>
              </div>
              <div class="pl-tail-bar-wrap">
                <div class="pl-tail-meta"><span>實感型 S 總和（4 型合計）</span><strong>13.8%</strong></div>
                <div class="pl-tail-track"><div class="pl-tail-fill" style="width:65%; background:#8AA3B7;"></div></div>
              </div>
              <div class="pl-tail-bar-wrap">
                <div class="pl-tail-meta"><span>最少類別：ESTJ（39 筆）</span><strong>0.45%</strong></div>
                <div class="pl-tail-track"><div class="pl-tail-fill" style="width:3%; background:#B37455;"></div></div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_diff:
        thresholds_str = "、".join(
            f"{ax}={float(bundle['thresholds'][ax]):.2f}" for ax in bundle["axes_order"]
        )
        st.markdown(
            f"""
            <div class="pl-card">
              <div class="pl-card-title">線上部署模型 vs 離線集成基準</div>
              <table class="pl-table">
                <thead>
                  <tr><th>項目</th><th>線上 LiveDemo 部署模型</th><th>離線純 ML 集成基準</th></tr>
                </thead>
                <tbody>
                  <tr>
                    <td><strong>模型架構</strong></td>
                    <td>5-fold Platt 校準 Logistic Regression（單一輕量線性模型）</td>
                    <td>LR + LinearSVC + LightGBM 軟投票集成</td>
                  </tr>
                  <tr>
                    <td><strong>決策閾值</strong></td>
                    <td>驗證集調校並存於 bundle（<code>{html.escape(thresholds_str)}</code>）</td>
                    <td>Locked Test Set 評估基準</td>
                  </tr>
                  <tr>
                    <td><strong>參考指標</strong></td>
                    <td>強調推論即時性、機率校準與可解釋權重</td>
                    <td>16 型全中 <strong>35.87%</strong>、至少中 3 軸 <strong>75.96%</strong>、至少中 2 軸 <strong>94.24%</strong></td>
                  </tr>
                </tbody>
              </table>
              <div class="pl-muted" style="margin-top:0.55rem; font-size:0.84rem;">
                ※ 上述 35.87% 與 75.96% 來自離線軟投票集成在 Locked Test Set 的評估結果，<strong>並非</strong>本網頁單一部署模型的測試分數。
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="pl-card">
          <div class="pl-card-title">5 項解讀限制與研究倫理聲明</div>
          <ol style="margin:0.35rem 0 0 1.2rem; line-height:1.75; font-size:0.94rem;">
            <li><strong>語言與長度限制</strong>：訓練語料來自英文論壇，僅適用於英文文本；非英文、高度反諷或少於 50 詞的短句會顯著降低穩定度。</li>
            <li><strong>自陳標籤偏差</strong>：原始資料為用戶自我回報（Self-reported），可能含有誤判與社會期許偏差。</li>
            <li><strong>社群先驗傾斜</strong>：PersonalityCafe 中內向直覺型（<code>INxx</code>）比例明顯偏高，模型反映的是「線上文字溝通風格」，而非固定人格。</li>
            <li><strong>獨立假設與 XAI 近似性</strong>：4×4 機率地圖假設四軸獨立相乘，且語言歸因（<code>xᵢ × wᵢ</code>）為平衡權重線性近似，非校準機率的精確拆解。</li>
            <li><strong>非醫療與合規邊界</strong>：本系統僅供語言分析研究展示，<strong>不可作為臨床心理／醫療診斷依據，並禁止用於求職招募、績效考核或信用篩選</strong>。</li>
          </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # 若 assets/ 內已有診斷圖表，於頁面下方選擇性呈現
    asset_items = [
        ("confusion_matrix.png", "四軸正規化混淆矩陣", "Locked Test Set；四軸採用驗證集調校門檻。"),
        ("type_confusion_matrix.png", "16 型分類錯誤分布", "Locked Test Set；每列正規化顯示預測分布。"),
        ("calibration_curve.png", "機率校準曲線", "Validation Set；比較校準前後的可靠度。"),
        ("xai_drivers.png", "四軸 Top-20 語言特徵", "Logistic Regression 係數近似貢獻。"),
    ]
    existing_assets = [
        (fn, title, cap) for fn, title, cap in asset_items
        if os.path.isfile(os.path.join(APP_DIR, "assets", fn))
    ]
    if existing_assets:
        with st.expander("展開檢視訓練診斷圖表（assets/）", expanded=False):
            for i in range(0, len(existing_assets), 2):
                cols = st.columns(2, gap="large")
                for idx, (fn, title, cap) in enumerate(existing_assets[i:i + 2]):
                    with cols[idx]:
                        st.markdown(f"**{title}**")
                        st.image(os.path.join(APP_DIR, "assets", fn), use_container_width=True)
                        st.caption(cap)
