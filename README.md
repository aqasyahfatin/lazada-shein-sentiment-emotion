# Comparative Sentiment Analysis and Emotion Analysis on Lazada and Shein
### WIX3002 Social Informatics Group Assignment UM

> An NLP analytics pipeline and comparative study evaluating 93,041 consumer app reviews across **Lazada** and **Shein** to quantify emotional drivers of customer satisfaction, app churn, and UX pain points using VADER sentiment scoring and NRCLex emotional profiling.

## Executive Summary & Headline Benchmarks

E-commerce platforms struggle to identify why app store ratings fluctuate and which operational friction points drive customer churn. This project benchmarked user sentiment and granular emotional profiles across **52,606 Lazada reviews** and **40,435 Shein reviews**, establishing a ground-truth baseline against 1–5 star user ratings.

### Key Performance & Sentiment Summary

| Benchmark Metric | Lazada App | Shein App | Winning Benchmark & Business Insight |
| :--- | :---: | :---: | :--- |
| **Positive Sentiment Share** | 58.55% | **81.33%** | **Shein +22.78%** higher positive sentiment engagement |
| **Negative Sentiment Risk** | 32.74% | **15.91%** | **Lazada suffers 2.06× higher** negative sentiment ratio |
| **Mean VADER Compound Score** | 0.18 | **0.55** | **Shein scores 3× higher** in overall user valence (-1 to +1 scale) |
| **Dominant Emotional Driver** | Anticipation (0.134) | **Joy (0.155)** | **Shein drives post-purchase delight**; Lazada drives order anxiety |
| **Primary Friction Emotion** | **Anger (0.037)** | Disgust (0.015) | **Lazada anger score is +48% higher** than Shein |

## Business Problem & Context

App store star ratings provide a noisy, aggregate view of user satisfaction without revealing *why* users delete an app or leave negative feedback. This project answers three core business questions:
1. **Sentiment Quantification**: What percentage of customer reviews represent actionable negative feedback versus positive brand advocacy?
2. **Emotional Root-Cause Analysis**: Which specific emotions (Joy, Anger, Trust, Fear, Sadness) drive positive engagement or app abandonment?
3. **Operational Pain Point Breakdown**: What specific operational areas (ads, shipping fees, product quality, app stability) trigger high-anger or high-disgust reviews?

## Dataset & GitHub Exclusion Notice

Due to GitHub file size restrictions (>100 MB per repository asset), raw and processed review CSV files are excluded from this repository via `.gitignore` and cited below.

* **Original Corpus**: 94,500 raw reviews sourced from Kaggle ([Shopping App Reviews Dataset](https://www.kaggle.com/datasets/jocelyndumlao/shoppingappreviews-dataset)).
* **Cleaned Analytical Corpus**:
  * **Lazada**: 52,606 reviews (down from 54,000 after removing 167 duplicates & 1,227 non-English entries).
  * **Shein**: 40,435 reviews (down from 40,500 after removing 6 duplicates & 59 non-English entries).

### Dual-Pipeline Text Preprocessing
* **`text_light` Pipeline**: Preserves capitalization, punctuation, and structural cues; removes raw URLs and extra whitespace. Optimized for **VADER sentiment intensity** and **NRCLex emotion matching**.
* **`text_heavy` Pipeline**: Lowercased, stripped of non-alphabetic characters and NLTK stopwords. Used for **n-gram frequency modeling** and **word cloud extraction**.

## Methodology & Technical Architecture

[Raw App Reviews] ➔ [Language Filter & Duplicate Removal] ➔ [Star Score Auto-Labelling Baseline (1-2: Neg, 3: Neu, 4-5: Pos)] ➔ [VADER Lexicon Compound Scoring (-1 to +1)] ➔ [NRCLex Plutchik 8-Emotion Mapping] ➔ [Cross-Lexicon & Star Rating Agreement Evaluation]

1. **Star-Rating Baseline**: Reviews are categorized into ground-truth baseline labels based on user star scores (1–2 stars = Negative, 3 stars = Neutral, 4–5 stars = Positive).
2. **VADER Sentiment Classifier**: Computes valence scores per review using a rules-based intensity lexicon, thresholding at compound scores $> 0.05$ (Positive), $< -0.05$ (Negative), and $[-0.05, 0.05]$ (Neutral).
3. **NRCLex Emotional Profiling**: Maps token frequencies to Plutchik 8 core emotions (Joy, Anger, Sadness, Fear, Surprise, Disgust, Trust, Anticipation).

## Deep-Dive Findings & Keyword Friction Analysis

### 1. The Emotion Gap
* **Shein Strengths**: Leads significantly in **Joy (+0.070 gap)** and maintains higher baseline **Trust (0.128)** and **Anticipation (0.137)**.
* **Lazada Weaknesses**: Shows elevated negative emotion scores across **Anger (+0.012 gap)**, **Fear (+0.010 gap)**, **Sadness (+0.006 gap)**, and **Disgust (+0.005 gap)**.

### 2. Pain Point Keyword Breakdown
* **Lazada High-Anger Triggers**: `annoying`, `ads`, `shipping`, `fee`, `app`, `money`. Users are primarily frustrated by aggressive in-app advertising, high shipping fees, and app performance glitches.
* **Shein High-Disgust Triggers**: `order`, `clothes`, `disappointed`, `quality`, `time`. Frustrations center on garment quality expectations and delivery wait times rather than app technical issues.

## Failure Analysis & Model Limitations ("Where It Breaks")

* **Word-Level Lexicon Ignorance**: NRCLex evaluates emotions word-by-word without syntactic context. Phrases containing negation (e.g., *"not happy"*) can misattribute positive emotion tokens to negative reviews.
* **Sarcasm & Mixed Sentiment Neutralization**: VADER compound scoring struggles with sarcastic reviews (e.g., *"Great app if you love losing money"*), assigning compound scores near zero.
* **Language Filtering Bias**: Filtering for English reviews removed 1,227 Lazada reviews (~2.3% of corpus) containing localized Southeast Asian slang (e.g., Manglish/Singlish), slightly underrepresenting regional user sentiment.

## Repository Structure & Quick Start

### Directory Layout
```
lazada-shein-sentiment-emotion/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── raw/          lazada.csv, shein.csv (not included)
│   ├── processed/    lazada_clean.csv, shein_clean.csv, combined_clean.csv (not included)
│   └── results/      lazada_with_emotions.csv, shein_with_emotions.csv,
│                     lazada_vader.csv, shein_vader.csv (not included)
├── src/
│   └── 01_preprocess.py
├── notebooks/
│   ├── 02_vader_sentiment.ipynb
│   ├── 03_nrclex_emotion.ipynb
│   └── 04_visualisations.ipynb
└── figures/
    ├── vader/
    ├── nrclex/
    └── summary/
```


### Reproducibility Steps
```bash
# 1. Clone repository and setup environment
git clone <your-repository-url>
cd lazada-shein-sentiment-emotion
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies & NLTK/TextBlob corpora
pip install -r requirements.txt
python -m textblob.download_corpora

# 3. Download raw dataset into data/raw/ and run preprocessing
python src/01_preprocess.py

# 4. Execute analytics notebooks in sequential order
jupyter lab
# Run: 02_vader_sentiment.ipynb ➔ 03_nrclex_emotion.ipynb ➔ 04_visualisations.ipynb

