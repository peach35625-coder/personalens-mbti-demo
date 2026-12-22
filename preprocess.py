import html
import re
import numpy as np
import pandas as pd

MBTI_TYPES = [
    "infj", "entp", "intp", "intj", "entj", "enfj", "infp", "enfp",
    "isfp", "istp", "isfj", "istj", "estp", "esfp", "estj", "esfj",
]
LEAKAGE_WORDS = (
    MBTI_TYPES
    + [t + "s" for t in MBTI_TYPES]
    + ["mbti", "mbtis", "personalitycafe", "perc", "cognitive function", "functions"]
)

LEAKAGE_PATTERN = re.compile(
    r"\b(" + "|".join(re.escape(w) for w in LEAKAGE_WORDS) + r")(?:'s)?\b",
    flags=re.IGNORECASE,
)
URL_PATTERN = re.compile(r"(?:http[s]?://|www\.)[^\s|]+", flags=re.IGNORECASE)

FP_PRONOUNS = {"i", "me", "my", "mine", "myself"}
SP_PRONOUNS = {"you", "your", "yours", "yourself", "we", "us", "our", "ours", "ourselves","yourselves"}

STYLO_COLUMNS = [
    "post_count", "avg_post_len", "std_post_len", "excl_ratio", "quest_ratio",
    "ellipsis_ratio", "quote_paren_ratio", "upper_word_ratio",
    "fp_pronoun_ratio", "sp_pronoun_ratio", "url_per_post",
]


def clean_and_mask_text(raw_text: str):
    """
    執行與訓練管線 100% 一致的文本清洗與防標籤洩漏遮罩。
    回傳: (遮罩後合併文本, 攔截到的洩漏詞清單, 清洗後貼文列表)
    """
    posts = raw_text.split("|||")
    cleaned_posts = []

    for p in posts:
        p_clean = html.unescape(p)
        p_clean = URL_PATTERN.sub(" <URL> ", p_clean)
        p_clean = p_clean.lower().replace("<url>", "<URL>")
        p_clean = re.sub(r"\s+", " ", p_clean).strip()
        cleaned_posts.append(p_clean)

    unmasked_joined = " ||| ".join(cleaned_posts)
    caught_keywords = sorted(
        {
            match.group(1).upper()
            for match in LEAKAGE_PATTERN.finditer(unmasked_joined)
        }
    )
    masked_joined = LEAKAGE_PATTERN.sub("<MASK_TYPE>", unmasked_joined)

    return masked_joined, caught_keywords, cleaned_posts


def extract_stylometric_df(raw_text: str, masked_text: str, cleaned_posts=None) -> pd.DataFrame:
    """
    萃取與訓練期完全一致的 11 維寫作風格特徵 DataFrame（Shape: (1, 11)）。
    """
    posts = masked_text.split("|||")
    post_count = max(len(posts), 1)
    word_lens = [len(p.split()) for p in posts]
    total_chars = max(len(masked_text), 1)

    clean_cased = LEAKAGE_PATTERN.sub(" ", URL_PATTERN.sub(" ", raw_text))
    raw_tokens = re.findall(r"\b[A-Za-z]{2,}\b", clean_cased)
    upper_words = sum(1 for w in raw_tokens if w.isupper())

    clean_lower = re.sub(r"<(URL|MASK_TYPE)>", " ", masked_text, flags=re.IGNORECASE)
    lower_tokens = re.findall(r"\b[a-z]+\b", clean_lower.lower())

    feats = [[
        float(post_count),
        float(np.mean(word_lens)) if word_lens else 0.0,
        float(np.std(word_lens)) if word_lens else 0.0,
        masked_text.count("!") / total_chars,
        masked_text.count("?") / total_chars,
        masked_text.count("...") / total_chars,
        (masked_text.count('"') + masked_text.count("'") + masked_text.count("(") + masked_text.count(")")) / total_chars,
        upper_words / max(len(raw_tokens), 1),
        sum(1 for w in lower_tokens if w in FP_PRONOUNS) / max(len(lower_tokens), 1),
        sum(1 for w in lower_tokens if w in SP_PRONOUNS) / max(len(lower_tokens), 1),
        masked_text.count("<URL>") / post_count,
    ]]

    return pd.DataFrame(feats, columns=STYLO_COLUMNS)
