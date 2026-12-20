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
    from .process import clean_and_mask_text, extract_stylometric_df
else:
    from process import clean_and_mask_text, extract_stylometric_df

APP_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(APP_DIR, "models")
MAX_INPUT_CHARS = 15000

st.set_page_config(page_title="PersonaLens | MBTI 四維人格光譜預測", layout="wide")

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
    "範例 5：複雜語境測試（包含多種語氣）": (
        "If we completed SEGA's game console, we would have built inferior technology, be incompatible with Windows, and be too far behind to catch up. But we would be out of money if we didn't finish the contract. Either way, we would be out of business. ||| "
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

if "user_input" not in st.session_state:
    st.session_state["user_input"] = PRESETS["範例 1：理性系統分析（偏 INTJ / INTP）"]


def set_preset(text: str):
    st.session_state["user_input"] = text


def truncate_at_word_boundary(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text

    prefix = text[:limit]
    if text[limit].isspace():
        return prefix.rstrip()

    boundary = max((index for index, char in enumerate(prefix) if char.isspace()), default=-1)
    return prefix[:boundary].rstrip() if boundary >= 0 else prefix


def run_inference(raw_text: str):
    masked_text, caught_keywords, _ = clean_and_mask_text(raw_text)

    # 組合與訓練期 100% 一致的特徵矩陣（含 StandardScaler 與 L2 正規化對齊）
    X_w = word_vec.transform([masked_text])
    X_c = char_vec.transform([masked_text])
    stylo_df = extract_stylometric_df(raw_text, masked_text)
    stylo_arr = stylo_scaler.transform(stylo_df) if (bundle.get("use_scaled_stylo") and stylo_scaler is not None) else stylo_df.values
    if bundle.get("has_l2_norm") and l2_norm is not None:
        stylo_arr = l2_norm.transform(stylo_arr)

    X_in = hstack([X_w, X_c, csr_matrix(stylo_arr)]).tocsr()

    axes_order = bundle["axes_order"]
    cfg = bundle["axes_config"]
    thresholds = bundle["thresholds"]
    margin = bundle["borderline_margin"]
    feat_names = np.asarray(bundle["feature_names"])
    if feat_names.size != X_in.shape[1]:
        raise ValueError(
            f"Inference matrix has {X_in.shape[1]} features but the bundle has {feat_names.size} feature names."
        )
    x_dense = X_in.toarray()[0]
    readable_mask = ~np.char.startswith(feat_names.astype(str), "char: ")
    readable_idx = np.where(readable_mask)[0]

    axis_results = {}
    strict_letters, spectrum_letters = [], []
    xai_drivers = {}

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
            drivers = [(feat_names[readable_idx[i]], float(r_contrib[i])) for i in top_sub if r_contrib[i] > 1e-4]
        else:
            top_sub = np.argsort(r_contrib)[:5]
            drivers = [(feat_names[readable_idx[i]], float(r_contrib[i])) for i in top_sub if r_contrib[i] < -1e-4]
        xai_drivers[ax] = drivers

    # 計算 16 型四軸聯合機率以產出 Top-3 候選組合
    all_16_probs = []
    axis_options = [(cfg[ax]["neg"], cfg[ax]["pos"]) for ax in axes_order]
    for combo in itertools.product(*axis_options):
        mbti_code = "".join(combo)
        prob = 1.0
        for ax, letter in zip(axes_order, combo):
            res = axis_results[ax]
            prob *= res["p_pos"] if letter == res["pos_l"] else res["p_neg"]
        all_16_probs.append((mbti_code, prob))

    all_16_probs.sort(key=lambda x: x[1], reverse=True)

    return {
        "strict_type": "".join(strict_letters),
        "spectrum_type": "".join(spectrum_letters),
        "axis_results": axis_results,
        "top3": all_16_probs[:3],
        "caught_keywords": caught_keywords,
        "masked_preview": masked_text,
        "xai_drivers": xai_drivers,
    }


# ================= 主畫面與三分頁 =================
st.title("PersonaLens｜MBTI 四維人格光譜預測 LiveDemo")
st.caption("100% 嚴格標籤防洩漏 • 四軸獨立二元分類 • Platt 機率校準與邊界型 (x) 診斷")

tab1, tab2, tab3 = st.tabs([
    "🎯 Tab 1：即時人格預測互動區",
    "📊 Tab 2：模型表現與資料集洞察",
    "⚠️ Tab 3：使用說明與限制揭露",
])

# ----------------- TAB 1 -----------------
with tab1:
    st.caption(
        "ℹ️ 本工具僅供**英文**線上文本溝通風格分析研究展示，**非**臨床心理或醫療診斷依據，且**禁止**用於求職招募或信用篩選（詳見 Tab 3）。"
    )
    st.markdown("#### 1. 輸入英文貼文或自我介紹（建議 ≥ 30～50 字效果最佳）")

    # 上方全寬：5 組範例按鈕分為兩排（最多每排 3 顆），投影機放大 125% 也不會擠壓換行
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

    # 核心改動：範例按鈕下方切分為左右兩欄
    col_input, col_output = st.columns([1.0, 1.25], gap="large")
    res = None

    # 左欄：文字輸入框 + 執行按鈕
    with col_input:
        raw_input = st.text_area(
            "請輸入英文文本（支援多段貼文以 ||| 分隔）：",
            key="user_input",
            height=260,
            placeholder="Paste English posts or self-introduction here...",
        )
        run_clicked = st.button(
            "🚀 執行即時推論與 XAI 語言歸因",
            type="primary",
            use_container_width=True,
        )

    # 右欄：2. 預測結果與候選光譜 + 3. 四維度光譜條（改為上下堆疊）
    with col_output:
        if not run_clicked:
            st.markdown("#### 2. 預測結果與候選光譜")
            st.info("👈 點擊左側「🚀 執行即時推論與 XAI 語言歸因」後，預測結果與四維光譜條將顯示於此。")
        else:
            text_clean = raw_input.strip()
            if not text_clean:
                st.error("輸入內容為空，請輸入英文句子或點擊上方預設範例。")
            else:
                if len(text_clean) > MAX_INPUT_CHARS:
                    st.warning(f"輸入文本超過 {MAX_INPUT_CHARS:,} 字元，已在單字邊界截斷前段進行推論。")
                    text_clean = truncate_at_word_boundary(text_clean, MAX_INPUT_CHARS)

                ascii_letters = re.findall(r"[A-Za-z]", text_clean)
                ascii_ratio = len(ascii_letters) / max(len(text_clean), 1)
                if ascii_ratio < 0.5:
                    st.warning("⚠️ 偵測到非英文比例偏高：模型基於英文語料訓練，中文、純數字或純符號輸入可能產生偏差。")

                english_word_count = len(re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", text_clean))
                if not ascii_letters:
                    st.error("未偵測到英文字母。本模型僅支援英文文本分析，請輸入英文句子或點擊上方預設範例。")
                else:
                    if english_word_count < 30:
                        st.info(f"💡 目前僅輸入 {english_word_count} 個英文單字（少於建議的 30 字），語境較短可能觸發光譜邊界標記（x）。")

                    try:
                        res = run_inference(text_clean)
                    except Exception:
                        logger.exception("Unexpected error during inference.")
                        st.error("推論過程發生未預期錯誤，請稍後重試或檢查輸入內容。")
                        res = None

                if res is not None:
                    if res["caught_keywords"]:
                        st.success(
                            f"🛡️ **Pipeline 防標籤洩漏已啟動**：自動偵測並遮罩 {len(res['caught_keywords'])} 個敏感字眼 "
                            f"`{res['caught_keywords']}`，確保模型完全不依賴關鍵字作弊！"
                        )

                    st.markdown("#### 2. 預測結果與候選光譜")
                    s_type = res["strict_type"]
                    sp_type = res["spectrum_type"]
                    st.metric(
                        label="Top-1 預測類型（嚴格四字母 / 含邊界光譜）",
                        value=f"{s_type}  （光譜：{sp_type}）",
                        delta=MBTI_TAGLINES.get(s_type, ""),
                    )
                    if "x" in sp_type:
                        margin = float(bundle["borderline_margin"])
                        st.caption(f"註：`x` 代表該維度校準機率落於最佳門檻 ±{margin:.2f} 模糊邊界帶內，屬雙向均衡特質。")

                    st.markdown("**Top-3 候選人格組合（四軸聯合機率）**")
                    for rank, (code, prob) in enumerate(res["top3"], 1):
                        st.write(f"**#{rank} {code}**（{MBTI_TAGLINES.get(code, '')}）— 聯合機率 `{prob:.1%}`")

                    st.divider()

                    st.markdown("#### 3. 四維度光譜條（4-Axis Calibrated Probability Bars）")
                    for ax in bundle["axes_order"]:
                        info = res["axis_results"][ax]
                        badge = "⚖️ 邊界型 (x)" if info["is_borderline"] else f"✅ 傾向 {info['chosen']}"
                        st.markdown(
                            f"**{info['label']}** ｜ `{info['neg_l']}: {info['p_neg']:.1%}` vs `{info['pos_l']}: {info['p_pos']:.1%}` "
                            f"（門檻 `{info['th']:.2f}` → {badge}）"
                        )
                        st.progress(min(max(info["p_pos"], 0.0), 1.0))

    # 底部全寬：4. XAI 語言歸因（4 欄並排）
    if res is not None:
        st.divider()
        st.markdown("#### 4. 模型可解釋性：觸發本次判斷的關鍵特徵（Why this result?）")
        st.caption(
            "下列 xᵢ × wᵢ 是以 class_weight='balanced' Logistic Regression 權重計算的近似特徵貢獻；"
            "預測機率則來自 5-fold 校準模型，並非校準機率的精確分解。"
        )
        xai_cols = st.columns(4)
        for idx, ax in enumerate(bundle["axes_order"]):
            with xai_cols[idx]:
                info = res["axis_results"][ax]
                st.markdown(f"**{ax} → 判定 `{info['chosen']}`**")
                drivers = res["xai_drivers"][ax]
                if not drivers:
                    st.caption("表現接近基準均值")
                else:
                    for fname, score in drivers:
                        st.write(f"- `{fname}` (`{score:+.3f}`)")
# ----------------- TAB 2 -----------------
with tab2:
    st.markdown("#### 資料集特性與模型評估參考")
    st.write(
        "訓練資料源自 Kaggle `mbti_1.csv`（共 **8,675** 位用戶貼文串）。由於類別呈 **47 倍** 極端長尾分布"
        "（INFP 佔 21.1%、ESTJ 僅 39 筆，實感型 S 僅佔 13.8%）。LiveDemo 部署的是 5-fold 校準 Logistic Regression，"
        "四軸決策門檻由驗證集調校並保存於模型 bundle。下列 35.87% 與 75.96% 則是 LR + LinearSVC + LightGBM "
        "純 ML 軟投票集成在 Locked Test Set 的基準結果，並非 LiveDemo 部署模型的測試分數。"
    )
    deployment_thresholds = "、".join(
        f"{ax}={bundle['thresholds'][ax]:.2f}" for ax in bundle["axes_order"]
    )
    st.caption(f"LiveDemo 驗證集決策門檻：{deployment_thresholds}")
    m1, m2, m3 = st.columns(3)
    m1.metric("純 ML 集成基準｜16 型全中率", "35.87%", "Locked Test Set")
    m2.metric("純 ML 集成基準｜至少命中 3 維", "75.96%", "Locked Test Set")
    m3.metric("防標籤洩漏遮罩率", "100.0%", "徹底清除 16 型縮寫與 MBTI 字眼")

    st.divider()
    st.markdown("#### 測試集診斷與模型解釋")

    def show_chart(filename: str, title: str, caption: str):
        st.markdown(f"##### {title}")
        asset_path = os.path.join(APP_DIR, "assets", filename)
        if os.path.isfile(asset_path):
            st.image(asset_path, use_container_width=True)
            st.caption(caption)
        else:
            st.info(f"圖表尚未匯出：`assets/{filename}`。請執行 Notebook 對應的繪圖 cell。")

    show_chart(
        "confusion_matrix.png",
        "四軸正規化混淆矩陣",
        "Locked Test Set；四軸使用 Validation Set 調校的門檻。",
    )

    chart_left, chart_right = st.columns(2, gap="large")
    with chart_left:
        show_chart(
            "type_confusion_matrix.png",
            "16 型分類錯誤分布",
            "Locked Test Set；每列正規化，呈現各真實類型的預測分布。",
        )
    with chart_right:
        show_chart(
            "calibration_curve.png",
            "機率校準曲線",
            "Validation Set；比較校準前後的機率可靠度。",
        )

    show_chart(
        "xai_drivers.png",
        "四軸 Top-20 語言特徵",
        "models_bal 的 Logistic Regression 係數近似特徵貢獻；不是校準機率的精確分解。",
    )

# ----------------- TAB 3 -----------------
with tab3:
    st.markdown("#### 使用說明、資料限制與研究倫理聲明")
    st.markdown("""
    1. **語言與語境限制**：模型訓練語料來自英文 PersonalityCafe 論壇，僅適用於**英文文本**；若輸入中文、極短問候句（少於 30 字）或高度反諷語氣，預測信心會顯著下降。
    2. **自陳偏差與先驗傾斜**：原始資料為用戶自我回報（Self-reported），且內向直覺型（`INxx`）佔比偏高，系統反映的是「線上文字溝通風格」，而非固定不變的心理特質。
    3. **非醫療與合規邊界**：本系統定位為語言風格分析技術原型，**不可作為臨床心理或醫療診斷依據，亦禁止用於求職招募或信用篩選等自動化決策**。
    """)