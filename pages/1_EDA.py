"""EDA page: sentiment, platform and timing, review length, language and vocabulary."""
import re
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.ticker import FuncFormatter

from theme import (CAT, INK, ORDER, SENT_COLOR, SENT_LABEL, kpi, load_data, new_fig, show,
                   wallpaper_html)

REQUIRED = ["reviewer_type", "platform", "date", "score_100", "sentiment", "language", "n_words"]
STOP = set(
    "a an and are as at be been but by can could did do does for from get got had has have he her "
    "him his how i if in is it its just me my no not of on one or our out she so than that the their "
    "them then there these they this to too us very was we were what when which who will with would "
    "you your gta game games rockstar grand theft auto like really even also much".split()
)


@st.cache_data
def top_words(n=10, per_class=5000):
    """Top words by number of reviews containing them (English user reviews, all platforms)."""
    df = load_data()
    df = df[(df["reviewer_type"] == "user") & (df["language"] == "en")]
    out = {}
    for k in ORDER:
        texts = df.loc[df["sentiment"] == k, "review"].dropna()
        texts = texts.sample(min(len(texts), per_class), random_state=42)
        c = Counter()
        for t in texts:
            c.update({w for w in re.findall(r"[a-z']{3,}", t.lower()) if w not in STOP})
        out[k] = c.most_common(n)
    return out


# ---------------------------------------------------------------- charts
def chart_sentiment(users):
    counts = users["sentiment"].value_counts().reindex(ORDER).fillna(0)
    fig, ax = new_fig()
    bars = ax.bar([SENT_LABEL[k] for k in ORDER], counts.values,
                  color=[SENT_COLOR[k] for k in ORDER], width=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}\n({v / counts.sum():.0%})",
                ha="center", va="bottom", color="#f4eefc", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.22)
    show(fig, ax, "User sentiment distribution", ylabel="Reviews")


def chart_critic_user(df):
    b = pd.crosstab(df["score_100"].round(-1), df["reviewer_type"], normalize="columns") * 100
    fig, ax = new_fig()
    x, w = np.arange(len(b)), 0.4
    for i, col in enumerate(b.columns):
        ax.bar(x + (i - 0.5) * w, b[col], w, label=col.title(), color=CAT[i % 2])
    ax.set_xticks(x)
    ax.set_xticklabels(b.index.astype(int))
    show(fig, ax, "Score distribution: critic vs user", "Score (nearest 10)", "% of reviews",
         legend={"loc": "upper center"})


def chart_platform(users):
    p = (pd.crosstab(users["platform"], users["sentiment"], normalize="index")
         .reindex(columns=ORDER, fill_value=0) * 100)
    fig, ax = new_fig(grid=None)
    left = np.zeros(len(p))
    for k in ORDER:
        ax.barh(list(p.index), p[k], left=left, color=SENT_COLOR[k], label=SENT_LABEL[k], height=0.55)
        for y, (l, v) in enumerate(zip(left, p[k])):
            if v >= 6:
                ax.text(l + v / 2, y, f"{v:.0f}%", ha="center", va="center",
                        color=INK, fontsize=11, fontweight="bold")
        left = left + p[k].values
    ax.set_xlim(0, 100)
    show(fig, ax, "Sentiment share by platform (user)", "% of reviews",
         legend={"ncol": 3, "loc": "upper center", "bbox_to_anchor": (0.5, -0.22)})


def chart_daily(users, min_n):
    d = users.dropna(subset=["date"]).assign(day=lambda x: x["date"].dt.normalize())
    g = (d.groupby(["day", "platform"])
         .agg(avg=("score_100", "mean"), n=("score_100", "size")).reset_index())
    g = g[g["n"] >= min_n]
    if g.empty:
        st.info("No day has that many reviews. Lower the minimum.")
        return
    fig, ax = new_fig()
    for i, (name, part) in enumerate(g.groupby("platform")):
        ax.plot(part["day"], part["avg"] / 10, marker="o", ms=4, lw=2, color=CAT[i % 2], label=name)
    ax.set_ylim(0, 10)
    fig.autofmt_xdate()
    show(fig, ax, "Average user score per day", ylabel="Score (0-10)", legend={"loc": "best"})


def chart_length(users):
    u = users[users["n_words"] > 0]
    keys = [k for k in ORDER if (u["sentiment"] == k).any()]
    fig, ax = new_fig()
    bp = ax.boxplot([u.loc[u["sentiment"] == k, "n_words"] for k in keys], patch_artist=True,
                    showfliers=False, widths=0.55, medianprops={"color": "white", "linewidth": 2},
                    whiskerprops={"color": "#b9a9d6"}, capprops={"color": "#b9a9d6"})
    for patch, k in zip(bp["boxes"], keys):
        patch.set(facecolor=SENT_COLOR[k], edgecolor="none")
    ax.set_xticklabels([SENT_LABEL[k] for k in keys])
    ax.set_yscale("log")
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    show(fig, ax, "Words per review (log scale)", ylabel="Words")


def chart_language(users):
    t = (pd.crosstab(users["sentiment"], users["language"].eq("en"), normalize="index")
         .reindex(index=ORDER, columns=[True, False], fill_value=0) * 100)
    fig, ax = new_fig()
    bottom = np.zeros(len(t))
    for i, (flag, name) in enumerate([(True, "English"), (False, "Non-English")]):
        ax.bar([SENT_LABEL[k] for k in ORDER], t[flag], bottom=bottom, color=CAT[i], label=name, width=0.6)
        for x, (b, v) in enumerate(zip(bottom, t[flag])):
            if v >= 6:
                ax.text(x, b + v / 2, f"{v:.0f}%", ha="center", va="center",
                        color=INK, fontsize=11, fontweight="bold")
        bottom = bottom + t[flag].values
    ax.set_ylim(0, 100)
    show(fig, ax, "English vs non-English by sentiment", ylabel="% of reviews",
         legend={"ncol": 2, "loc": "upper center", "bbox_to_anchor": (0.5, -0.1)})


def chart_words(col, key, words):
    with col:
        if not words:
            st.caption(f"{SENT_LABEL[key]}: no text.")
            return
        labels, counts = zip(*words[::-1])
        fig, ax = new_fig(3.8, 3.8, grid="x")
        ax.barh(labels, counts, color=SENT_COLOR[key], height=0.65)
        show(fig, ax, SENT_LABEL[key], xlabel="Reviews containing")


# ---------------------------------------------------------------- layout
def hero(df, users):
    left, right = st.columns([3, 2], gap="large")
    with left:
        st.markdown(wallpaper_html(), unsafe_allow_html=True)
    with right:
        st.markdown('<div class="hero-title">GTA VI Reviews<br>Exploratory Data Analysis</div>'
                    '<div class="hero-sub">Metacritic critic and user reviews, PS5 and Xbox</div>',
                    unsafe_allow_html=True)
        a, b = st.columns(2)
        a.markdown(kpi("Total reviews", f"{len(df):,}")
                   + kpi("Avg user score (0-10)", f"{users['score_100'].mean() / 10:.1f}"),
                   unsafe_allow_html=True)
        b.markdown(kpi("User reviews", f"{len(users):,}")
                   + kpi("User score of 0", f"{(users['score_100'] == 0).mean():.0%}"),
                   unsafe_allow_html=True)


def run():
    df = load_data()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        st.error(f"Columns missing in the data file: {missing}")
        return

    platforms = sorted(df["platform"].dropna().unique())
    pick = st.sidebar.multiselect("Platform", platforms, default=platforms)
    df = df[df["platform"].isin(pick)]
    users = df[df["reviewer_type"] == "user"]
    if users.empty:
        st.warning("No user reviews for this selection.")
        return

    hero(df, users)
    st.write("")
    t1, t2, t3, t4 = st.tabs(["Sentiment and scores", "Platform and timing",
                              "Length and language", "Top words"])
    with t1:
        a, b = st.columns(2)
        with a:
            chart_sentiment(users)
        with b:
            chart_critic_user(df)
        st.caption(f"{(users['sentiment'] == 'negatif').mean():.0%} of user reviews are negative and "
                   f"{(users['score_100'] == 0).mean():.0%} give a score of 0.")
    with t2:
        a, b = st.columns(2)
        with a:
            chart_platform(users)
        with b:
            min_n = st.slider("Minimum reviews per day", 1, 200, 20,
                              help="Days with few reviews are noisy; raise this to smooth the line.")
            chart_daily(users, min_n)
    with t3:
        a, b = st.columns(2)
        with a:
            chart_length(users)
        with b:
            chart_language(users)
        med = users.groupby("sentiment")["n_words"].median()
        st.caption("Median words per review: " + " | ".join(
            f"{SENT_LABEL[k]} {med[k]:.0f}" for k in ORDER if k in med.index))
    with t4:
        if "review" not in df.columns:
            st.info("Add the `review` column to the data file to see top words.")
        else:
            top = top_words()
            for col, k in zip(st.columns(3), ORDER):
                chart_words(col, k, top[k])
            st.caption("English user reviews, all platforms. Each word counted once per review.")
    st.caption("Source: Metacritic (OmkarCloud / RapidAPI). Artwork belongs to Rockstar Games.")


run()
