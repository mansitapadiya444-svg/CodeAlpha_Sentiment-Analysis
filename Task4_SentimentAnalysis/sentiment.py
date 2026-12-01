"""CodeAlpha Data Analytics — Task 4: Sentiment Analysis.

Amazon Alexa review text, scored with the AFINN-111 lexicon (no download).
Labels: positive, negative, neutral. A second lexicon marks emotions.
Run:  python sentiment.py
"""

import json
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

OUT = Path(__file__).resolve().parent
CREAM, INK, RUST, STONE, MUTED = "#f7f4ef", "#1c1917", "#9a3412", "#44403c", "#78716c"
TOKEN = re.compile(r"[a-z']+")
NEGATION = {"not", "no", "never", "dont", "don", "doesnt", "isnt", "wasnt", "cant", "cannot", "wont", "nothing"}

EMOTION = {
    "joy": {"love", "loved", "amazing", "excellent", "happy", "awesome", "perfect", "glad", "wonderful", "pleased", "fun"},
    "anger": {"hate", "hated", "angry", "terrible", "worst", "useless", "stupid", "annoying", "frustrated", "ridiculous"},
    "sadness": {"disappointed", "disappointment", "sad", "unhappy", "regret", "waste", "poor"},
    "fear": {"worried", "scared", "afraid", "unsafe"},
    "disgust": {"disgusting", "gross", "horrible", "awful"},
}


def style(ax, title):
    ax.set_facecolor(CREAM)
    ax.figure.patch.set_facecolor(CREAM)
    ax.set_title(title, loc="left", color=INK, fontsize=13, pad=10)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color("#d6d3d1")
    ax.grid(axis="y", color="#e7e5e4", linewidth=0.7)


def load_afinn():
    lex = {}
    for line in (OUT / "AFINN-111.txt").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        word, score = line.rsplit("\t", 1)
        lex[word.lower()] = int(score)
    phrases = sorted((k for k in lex if " " in k), key=len, reverse=True)
    return lex, phrases


def tokens(text):
    return TOKEN.findall(text.lower())


def score_text(text, lex, phrases):
    raw = "" if pd.isna(text) else str(text).lower()
    score = 0
    for phrase in phrases:
        n = raw.count(phrase)
        if n:
            score += lex[phrase] * n
            raw = raw.replace(phrase, " ")
    toks = tokens(raw)
    i = 0
    while i < len(toks):
        word = toks[i]
        if word in NEGATION and i + 1 < len(toks) and toks[i + 1] in lex and " " not in toks[i + 1]:
            score -= lex[toks[i + 1]]
            i += 2
            continue
        score += lex.get(word, 0)
        i += 1
    return score


def label(score):
    if score > 0:
        return "positive"
    if score < 0:
        return "negative"
    return "neutral"


def emotion_hits(text):
    found = {name: 0 for name in EMOTION}
    words = set(tokens("" if pd.isna(text) else str(text)))
    for name, vocab in EMOTION.items():
        found[name] = len(words & vocab)
    return found


def main():
    plt.rcParams["font.family"] = "Times New Roman"
    lex, phrases = load_afinn()
    df = pd.read_csv(OUT / "amazon_alexa.tsv", sep="\t")
    df["date"] = pd.to_datetime(df["date"], format="%d-%b-%y")
    df["variation"] = df["variation"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    df["text"] = df["verified_reviews"].fillna("").astype(str)
    df["blank"] = df["text"].str.strip().eq("")
    df["score"] = df["text"].map(lambda t: score_text(t, lex, phrases))
    df["sentiment"] = df["score"].map(label)

    emo_rows = df["text"].map(emotion_hits)
    for name in EMOTION:
        df[name] = emo_rows.map(lambda d, name=name: d[name])
    emo_reviews = {name: int((df[name] > 0).sum()) for name in EMOTION}

    order = ["positive", "neutral", "negative"]
    counts = df["sentiment"].value_counts().reindex(order)
    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=140)
    bars = ax.bar(order, counts.values, color=[RUST, MUTED, INK], width=0.58)
    for bar, value in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value):,}", ha="center", va="bottom", color=INK, fontsize=9)
    style(ax, "Review text classified with AFINN")
    ax.set_ylabel("Reviews")
    ax.set_ylim(0, counts.max() * 1.14)
    fig.tight_layout()
    fig.savefig(OUT / "01_sentiment_labels.png", dpi=140, facecolor=CREAM)
    plt.close()

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=140)
    names = list(EMOTION)
    values = [emo_reviews[n] for n in names]
    ax.barh(names[::-1], values[::-1], color=RUST, height=0.58)
    for y, value in enumerate(values[::-1]):
        ax.text(value, y, f"  {value:,}", va="center", color=INK, fontsize=8)
    style(ax, "Reviews that use an emotion word")
    ax.set_xlabel("Reviews")
    fig.tight_layout()
    fig.savefig(OUT / "02_emotions.png", dpi=140, facecolor=CREAM)
    plt.close()

    weekly = df.groupby(df["date"].dt.to_period("W-SUN"))["sentiment"].value_counts(normalize=True).unstack(fill_value=0)
    for col in order:
        if col not in weekly.columns:
            weekly[col] = 0
    weekly = weekly[order]
    fig, ax = plt.subplots(figsize=(9.2, 3.8), dpi=140)
    ax.stackplot(
        range(len(weekly)),
        [weekly[c].values * 100 for c in order],
        labels=order,
        colors=["#c2410c", "#d6d3d1", "#1c1917"],
        alpha=0.9,
    )
    ax.set_xticks(range(len(weekly)))
    ax.set_xticklabels([p.start_time.strftime("%d %b") for p in weekly.index], rotation=0)
    style(ax, "How the mix of opinion moves week by week")
    ax.set_ylabel("Share of that week's reviews (%)")
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, ncol=3, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "03_sentiment_by_week.png", dpi=140, facecolor=CREAM)
    plt.close()

    prod = (
        df.groupby("variation")
        .agg(reviews=("sentiment", "size"), neg_rate=("sentiment", lambda s: (s == "negative").mean()))
        .query("reviews >= 50")
        .sort_values("neg_rate")
    )
    fig, ax = plt.subplots(figsize=(9.2, 5.2), dpi=140)
    bar_colors = [RUST if i == prod["neg_rate"].idxmax() else STONE for i in prod.index]
    ax.barh(prod.index, prod["neg_rate"] * 100, color=bar_colors, height=0.62)
    for y, (rate, reviews) in enumerate(zip(prod["neg_rate"], prod["reviews"])):
        ax.text(rate * 100 + 0.12, y, f"{rate:.1%}  (n={int(reviews)})", va="center", fontsize=8, color=INK)
    style(ax, "Negative language is not spread evenly across products")
    ax.set_xlabel("Share of reviews scored negative (%)")
    ax.set_xlim(0, max(prod["neg_rate"].max() * 100 + 5, 8))
    fig.tight_layout()
    fig.savefig(OUT / "04_negative_by_product.png", dpi=140, facecolor=CREAM)
    plt.close()

    # AFINN scores general English. In this catalogue "alarm" and "fire"
    # usually name the device, and "no" is a function word, so they are
    # left out of the opinion-word lists.
    skip_words = {"no", "not", "never", "dont", "alarm", "fire"}
    word_pos, word_neg = Counter(), Counter()
    for text in df.loc[~df["blank"], "text"]:
        for word in set(tokens(text)):
            if word in skip_words or word not in lex or " " in word:
                continue
            if lex[word] > 0:
                word_pos[word] += 1
            elif lex[word] < 0:
                word_neg[word] += 1

    star_bucket = df["rating"].map(lambda r: "positive" if r >= 4 else ("negative" if r <= 2 else "neutral"))
    agree = float((star_bucket == df["sentiment"]).mean())
    neg_on_one = float((df.loc[df["rating"] == 1, "sentiment"] == "negative").mean())
    pos_on_five = float((df.loc[df["rating"] == 5, "sentiment"] == "positive").mean())
    blank_n = int(df["blank"].sum())
    worst = prod["neg_rate"].idxmax()
    best = prod["neg_rate"].idxmin()

    def example(mask, pick):
        rows = df.loc[mask & ~df["blank"]].copy()
        if rows.empty:
            return "(none)"
        rows = rows.assign(length=rows["text"].str.len())
        rows = rows[rows["length"] <= 180]
        if rows.empty:
            rows = df.loc[mask & ~df["blank"]]
        row = rows.loc[rows["score"].idxmin() if pick == "min" else rows["score"].idxmax()]
        text = " ".join(row["text"].split())
        if len(text) > 160:
            text = text[:157] + "..."
        return f"score {int(row['score'])}, {int(row['rating'])} stars — {text}"

    lines = [
        "CODEALPHA DATA ANALYTICS",
        "TASK 4 — SENTIMENT ANALYSIS",
        "Source: Amazon Alexa review text (amazon_alexa.tsv)",
        f"Method: AFINN-111 lexicon ({len(lex):,} entries, including phrases such as 'not good').",
        "A following 'not' / 'never' / 'no' flips the next lexicon word.",
        "Score above 0 = positive, below 0 = negative, 0 = neutral.",
        "Emotions use a fixed word list for joy, anger, sadness, fear, and disgust.",
        "",
        "1. Positive, negative, neutral",
        f"   Reviews: {len(df):,}. Blank texts: {blank_n:,} (they score 0 and land in neutral).",
        f"   Positive: {int(counts['positive']):,} ({counts['positive'] / len(df):.1%})",
        f"   Neutral:  {int(counts['neutral']):,} ({counts['neutral'] / len(df):.1%})",
        f"   Negative: {int(counts['negative']):,} ({counts['negative'] / len(df):.1%})",
        f"   Mean AFINN score: {df['score'].mean():.2f}",
        f"   Check against stars: {agree:.1%} of reviews get the same label as the star bucket "
        "(4–5 positive, 3 neutral, 1–2 negative).",
        f"   Among 5-star reviews, {pos_on_five:.1%} are scored positive.",
        f"   Among 1-star reviews, {neg_on_one:.1%} are scored negative. "
        "The rest of the 1-star texts use few lexicon words, or they mix a complaint with a polite word.",
        "   Example, clearly positive (5 stars): " + example(df["rating"].eq(5), "max"),
        "   Example, clearly negative (1 or 2 stars): " + example(df["rating"].le(2), "min"),
        "",
        "2. Emotions",
        "   A review is counted once per emotion when it contains one of that emotion's words.",
    ]
    for name in EMOTION:
        lines.append(f"   - {name}: {emo_reviews[name]:,} reviews")
    lines += [
        "   Joy is the common emotion. Anger, sadness, and disgust are the complaint emotions "
        "and are much smaller, which matches the 5-star pile-up.",
        "",
        "3. Public opinion and the weekly trend",
        "   Words most often used from the positive side of the lexicon:",
        "   " + ", ".join(f"{w} ({c})" for w, c in word_pos.most_common(8)),
        "   Words most often used from the negative side:",
        "   " + ", ".join(f"{w} ({c})" for w, c in word_neg.most_common(8)),
        "   'Alarm' and 'fire' are negative in AFINN, but here they usually name the product, "
        "so they are not treated as complaint words.",
        "   Week by week the mix stays mostly positive. Early weeks have few reviews, so the "
        "small swings before July are thin samples, not a change of opinion. No week is "
        "majority negative.",
        "",
        "4. What to do with this for marketing and the product",
        f"   Marketing can honestly lead with praise. The repeated positive words are "
        f"{', '.join(w for w, _ in word_pos.most_common(5))}.",
        f"   Do not spend that message on every product equally. {worst} has the highest share "
        f"of negative-scored reviews among products with at least 50 reviews "
        f"({prod.loc[worst, 'neg_rate']:.1%}). {best} is the calmest on the same measure "
        f"({prod.loc[best, 'neg_rate']:.1%}).",
        f"   Product work should open the negative reviews of {worst} first, especially lines "
        "that also hit anger or sadness words, and should ignore blank texts.",
        "",
        "Charts saved in this folder:",
        "   01_sentiment_labels.png",
        "   02_emotions.png",
        "   03_sentiment_by_week.png",
        "   04_negative_by_product.png",
    ]
    report = "\n".join(lines) + "\n"
    (OUT / "FINDINGS.txt").write_text(report, encoding="utf-8")
    (OUT / "sentiment_stats.json").write_text(
        json.dumps(
            {
                "n": int(len(df)),
                "positive": int(counts["positive"]),
                "neutral": int(counts["neutral"]),
                "negative": int(counts["negative"]),
                "mean_score": float(df["score"].mean()),
                "agree_with_stars": agree,
                "emotions": emo_reviews,
                "highest_negative_product": worst,
                "highest_negative_rate": float(prod.loc[worst, "neg_rate"]),
                "lowest_negative_product": best,
                "lowest_negative_rate": float(prod.loc[best, "neg_rate"]),
                "lexicon_entries": len(lex),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(report)


if __name__ == "__main__":
    main()
