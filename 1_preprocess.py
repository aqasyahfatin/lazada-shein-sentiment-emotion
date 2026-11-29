import re
from pathlib import Path
import pandas as pd

LAZADA_FILE = Path("lazada.csv")
SHEIN_FILE = Path("shein.csv")
OUTPUT_DIR = Path(".")

TEXT_COL = "content"
SCORE_COL = "score"

try:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    LANGDETECT_AVAILABLE = True

    def is_english(text: str) -> bool:
        try:
            return detect(text) == "en"
        except Exception:
            return False
except ImportError:
    LANGDETECT_AVAILABLE = False

    def is_english(text: str) -> bool:
        content_str = str(text)
        letters = re.findall(r"[a-zA-Z]", content_str)
        non_space = content_str.replace(" ", "")
        return len(letters) >= max(3, 0.5 * len(non_space))


try:
    import nltk
    from nltk.corpus import stopwords

    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords", quiet=True)
        STOPWORDS = set(stopwords.words("english"))
except ImportError:
    STOPWORDS = {
        "i", "me", "my", "myself", "we", "our", "ours", "ourselves", "you", "your",
        "yours", "he", "him", "his", "she", "her", "it", "its", "they", "them", "their",
        "what", "which", "who", "this", "that", "these", "those", "am", "is", "are",
        "was", "were", "be", "been", "being", "have", "has", "had", "do", "does", "did",
        "a", "an", "the", "and", "but", "if", "or", "because", "as", "until", "while",
        "of", "at", "by", "for", "with", "about", "into", "through", "to", "from", "in",
        "out", "on", "off", "then", "once", "here", "there", "all", "any", "both", "each",
        "few", "more", "most", "other", "some", "such", "no", "nor", "not", "only", "own",
        "so", "than", "too", "very", "can", "will", "just", "don", "should", "now",
    }


def clean_light(text: str) -> str:
    """Strip URLs and normalize whitespace while preserving casing and punctuation."""
    cleaned = re.sub(r"http\S+|www\.\S+", " ", str(text))
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def clean_heavy(text: str) -> str:
    """Lowercase, remove URLs/non-letters/stopwords, and filter short tokens for word clouds."""
    cleaned = str(text).lower()
    cleaned = re.sub(r"http\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    tokens = [token for token in cleaned.split() if token not in STOPWORDS and len(token) > 2]
    return " ".join(tokens)


def score_to_sentiment(score) -> str | None:
    """Map numeric 1-5 star ratings into negative, neutral, or positive sentiment classes."""
    try:
        rating = float(score)
    except (ValueError, TypeError):
        return None

    if rating <= 2:
        return "negative"
    if rating == 3:
        return "neutral"
    if rating >= 4:
        return "positive"
    return None


def preprocess_reviews(filepath: Path, app_label: str) -> pd.DataFrame:
    """Run the standardized cleaning and feature-preparation pipeline for one app dataset."""
    print(f"\nProcessing {app_label} ({filepath})...")
    df = pd.read_csv(filepath)
    initial_count = len(df)

    optional_cols = [c for c in ["thumbsUpCount", "at"] if c in df.columns]
    selected_cols = [TEXT_COL, SCORE_COL, *optional_cols]
    df = df[selected_cols].copy()
    df["app"] = app_label

    df = df.dropna(subset=[TEXT_COL, SCORE_COL])
    df = df[df[TEXT_COL].astype(str).str.strip() != ""]
    print(f"  Non-empty reviews: {len(df)} (dropped {initial_count - len(df)})")

    before_dedup = len(df)
    df = df.drop_duplicates(subset=[TEXT_COL])
    print(f"  After deduplication: {len(df)} (dropped {before_dedup - len(df)})")

    before_lang = len(df)
    df = df[df[TEXT_COL].apply(is_english)]
    print(
        f"  After English filter: {len(df)} (dropped {before_lang - len(df)}) "
        f"[langdetect={'enabled' if LANGDETECT_AVAILABLE else 'fallback'}]"
    )

    df["sentiment_label"] = df[SCORE_COL].apply(score_to_sentiment)
    df = df.dropna(subset=["sentiment_label"]).copy()

    df["text_light"] = df[TEXT_COL].apply(clean_light)
    df["text_heavy"] = df[TEXT_COL].apply(clean_heavy)
    df = df[df["text_light"].str.strip() != ""].copy()

    print(f"  Final cleaned rows: {len(df)}")
    for label, count in df["sentiment_label"].value_counts().items():
        print(f"    {label:<8}: {count}")

    return df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    lazada_df = preprocess_reviews(LAZADA_FILE, "Lazada")
    shein_df = preprocess_reviews(SHEIN_FILE, "Shein")
    combined_df = pd.concat([lazada_df, shein_df], ignore_index=True)

    lazada_df.to_csv(OUTPUT_DIR / "lazada_clean.csv", index=False)
    shein_df.to_csv(OUTPUT_DIR / "shein_clean.csv", index=False)
    combined_df.to_csv(OUTPUT_DIR / "combined_clean.csv", index=False)

    print("\nSaved outputs:")
    print(f"  - {OUTPUT_DIR / 'lazada_clean.csv'}")
    print(f"  - {OUTPUT_DIR / 'shein_clean.csv'}")
    print(f"  - {OUTPUT_DIR / 'combined_clean.csv'}")


if __name__ == "__main__":
    main()
