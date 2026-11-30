from pathlib import Path
import re
import pandas as pd


# Settings

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)

LAZADA_FILE = RAW / "lazada.csv"
SHEIN_FILE = RAW / "shein.csv"

TEXT_COL = "content"  # column holding the review text
SCORE_COL = "score"   # column holding the 1-5 star rating


# English detection (falls back to a simple check if langdetect is missing)

try:
    from langdetect import detect, DetectorFactory
    DetectorFactory.seed = 0  # consistent results

    def is_english(text):
        try:
            return detect(text) == "en"
        except Exception:
            return False
    LANGDETECT_AVAILABLE = True
except ImportError:
    def is_english(text):
        letters = re.findall(r"[a-zA-Z]", str(text))
        return len(letters) >= max(3, 0.5 * len(str(text).replace(" ", "")))
    LANGDETECT_AVAILABLE = False


# Stopwords (heavy cleaning only; falls back to a built-in list)

try:
    from nltk.corpus import stopwords
    import nltk
    try:
        STOPWORDS = set(stopwords.words("english"))
    except LookupError:
        nltk.download("stopwords")
        STOPWORDS = set(stopwords.words("english"))
except ImportError:
    STOPWORDS = {
        "i","me","my","myself","we","our","ours","ourselves","you","your",
        "yours","he","him","his","she","her","it","its","they","them","their",
        "what","which","who","this","that","these","those","am","is","are",
        "was","were","be","been","being","have","has","had","do","does","did",
        "a","an","the","and","but","if","or","because","as","until","while",
        "of","at","by","for","with","about","into","through","to","from","in",
        "out","on","off","then","once","here","there","all","any","both","each",
        "few","more","most","other","some","such","no","nor","not","only","own",
        "so","than","too","very","can","will","just","don","should","now"
    }


# Cleaning functions

def clean_light(text):
    """
    LIGHT cleaning - used for sentiment (VADER) and emotion (NRCLex).
    Keeps capitals and punctuation, because VADER uses them as signals
    (e.g. 'GREAT!!!' is stronger than 'great'). Only strips URLs and
    tidies whitespace.
    """
    text = str(text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def clean_heavy(text):
    """
    HEAVY cleaning - used ONLY for word clouds / most-common-words.
    Lowercases, removes punctuation/numbers/symbols, removes stopwords.
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    words = [w for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(words)


def score_to_sentiment(score):
    """Auto-label sentiment from the 1-5 star rating."""
    try:
        s = float(score)
    except (ValueError, TypeError):
        return None
    if s <= 2:
        return "negative"
    elif s == 3:
        return "neutral"
    elif s >= 4:
        return "positive"
    return None


# Cleaning pipeline (applied identically to each app)

def preprocess(filepath, app_label):
    print(f"\n=== Processing {app_label} ({filepath}) ===")

    df = pd.read_csv(filepath)
    start_rows = len(df)
    print(f"  Loaded {start_rows} rows.")

    keep = [c for c in [TEXT_COL, SCORE_COL, "thumbsUpCount", "at"] if c in df.columns]
    df = df[keep].copy()

    df["app"] = app_label

    # 1. drop rows with no review text or no score
    df = df.dropna(subset=[TEXT_COL, SCORE_COL])
    df = df[df[TEXT_COL].astype(str).str.strip() != ""]
    after_null = len(df)
    print(f"  After removing empty/null reviews: {after_null} "
          f"(removed {start_rows - after_null})")

    # 2. remove duplicate reviews (same text)
    df = df.drop_duplicates(subset=[TEXT_COL])
    after_dupes = len(df)
    print(f"  After removing duplicates: {after_dupes} "
          f"(removed {after_null - after_dupes})")

    # 3. light English filter
    df = df[df[TEXT_COL].apply(is_english)]
    after_eng = len(df)
    print(f"  After English filter: {after_eng} "
          f"(removed {after_dupes - after_eng}) "
          f"[langdetect={'on' if LANGDETECT_AVAILABLE else 'fallback'}]")

    # 4. auto-label sentiment from stars
    df["sentiment_label"] = df[SCORE_COL].apply(score_to_sentiment)
    df = df.dropna(subset=["sentiment_label"])

    # 5. make the two text versions
    df["text_light"] = df[TEXT_COL].apply(clean_light)
    df["text_heavy"] = df[TEXT_COL].apply(clean_heavy)

    df = df[df["text_light"].str.strip() != ""]
    final_rows = len(df)
    print(f"  FINAL clean rows: {final_rows}")

    print("  Sentiment breakdown:")
    for label, count in df["sentiment_label"].value_counts().items():
        print(f"    {label:>8}: {count}")

    return df


# Run

if __name__ == "__main__":
    lazada = preprocess(LAZADA_FILE, "Lazada")
    shein = preprocess(SHEIN_FILE, "Shein")

    lazada.to_csv(PROCESSED / "lazada_clean.csv", index=False)
    shein.to_csv(PROCESSED / "shein_clean.csv", index=False)

    combined = pd.concat([lazada, shein], ignore_index=True)
    combined.to_csv(PROCESSED / "combined_clean.csv", index=False)

    print("\n========================================================")
    print("DONE. Files saved to data/processed/:")
    print("  - lazada_clean.csv")
    print("  - shein_clean.csv")
    print("  - combined_clean.csv")
    print("========================================================")
    print("\nColumns in the clean files:")
    print("  content         -> original review text")
    print("  score           -> original 1-5 star rating")
    print("  app             -> 'Lazada' or 'Shein'")
    print("  sentiment_label -> auto-label from stars (pos/neu/neg)")
    print("  text_light      -> lightly cleaned (USE FOR VADER + NRCLex)")
    print("  text_heavy      -> heavily cleaned (USE FOR WORD CLOUDS ONLY)")
