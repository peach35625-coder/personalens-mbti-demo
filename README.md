# PersonaLens｜MBTI 四維人格光譜預測 LiveDemo

純 CPU、離線友善的英文文本溝通風格分析 Demo（Word/Char-wb TF-IDF + 11 維寫作風格特徵 + 5-fold Platt 校準 Logistic Regression），支援防標籤洩漏遮罩、邊界型（`x`）診斷與近似 XAI 語言歸因。

## 本機執行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 部署至 Streamlit Community Cloud

- Main file path: `app.py`
- Python version: `3.12`

## 合規與限制聲明

- **語言限制**：模型基於英文 PersonalityCafe 論壇語料訓練，僅適用於**英文文本**；中文或極短句（< 30 字）預測可靠度低。
- **系統定位**：反映線上文字溝通風格，具自陳偏差與 `INxx` 先驗傾斜，非固定心理特質。
- **非醫療與禁用場景**：不可作為臨床心理或醫療診斷依據，且**禁止**用於求職招募或信用篩選等自動化決策。
- **隱私說明**：無狀態即時推論，不留存使用者輸入內容。
