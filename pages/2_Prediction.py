"""Prediction page: paste a review, get the predicted Metacritic user score (0-10)."""
import html
import zlib

import numpy as np
import streamlit as st

from theme import MODEL, SENT_COLOR, SENT_LABEL, grid, load_data

TEST_MAE = 1.55  # test-set MAE of the saved model (notebook, Chapter 9)
EXAMPLES = {
    "Positive": "Easily the best open world I have played. The story hooked me from the first hour, "
                "Vice City feels alive and the graphics are stunning. Worth every minute of the wait.",
    "Neutral": "It's okay, some good parts but nothing special.",
    "Negative": "Constant crashes and frame drops on my console. The missions feel repetitive and it is "
                "not worth the price. Very disappointed.",
}


@st.cache_resource(show_spinner="Loading the model...")
def load_model():
    import tensorflow as tf  # imported here so the other pages stay fast
    return tf.keras.models.load_model(MODEL)


def predict(text):
    import tensorflow as tf
    out = load_model()(tf.constant([[text]]), training=False)  # raw text in, score out
    return float(np.clip(out.numpy().ravel()[0], 0, 10))


def sentiment_of(score):
    return "negatif" if score < 4.5 else "netral" if score < 7.5 else "positif"


def use_example(text):
    st.session_state["review"] = text
    st.session_state["go"] = True


def result_card(score):
    key = sentiment_of(score)
    return (
        '<div class="card">'
        '<div class="hero-sub" style="margin-bottom:0">Predicted user score</div>'
        f'<div class="score">{score:.1f}<small> / 10</small></div>'
        f'<span class="chip" style="background:{SENT_COLOR[key]}">{SENT_LABEL[key]}</span>'
        f'<div class="meter"><div class="pin" style="left:{score * 10:.1f}%"></div></div>'
        '<div class="scale"><span>0</span><span>5</span><span>10</span></div>'
        f'<div class="hint">Typical error of this model: about {TEST_MAE} points (test MAE).</div>'
        '</div>'
    )


def similar_reviews(df, score, text, n=3):
    pool = df[(df["reviewer_type"] == "user") & (df["language"] == "en")
              & df["n_words"].between(8, 60) & ((df["score_100"] - score * 10).abs() <= 5)]
    return pool.sample(min(n, len(pool)), random_state=zlib.crc32(text.encode()) % (2 ** 31))


st.markdown('<div class="hero-title">Review Score Predictor</div>'
            '<div class="hero-sub">Paste a GTA VI review. The model reads the text and estimates the '
            "Metacritic user score from 0 to 10.</div>", unsafe_allow_html=True)

df = load_data()
left, right = st.columns([3, 2], gap="large")
with left:
    text = st.text_area("Your review", key="review", height=190, max_chars=3000,
                        placeholder="Write or paste a review here...")
    st.caption("Predict your own review, or try an example:")
    b = st.columns(4)
    b[0].button("Predict score", type="primary", on_click=lambda: st.session_state.update(go=True))
    for col, (name, sample) in zip(b[1:], EXAMPLES.items()):
        col.button(name, on_click=use_example, args=(sample,))
    st.caption("Works best on English. On the test set the average error was about 1.4 points for "
               "English reviews and 2.0 for other languages.")

with right:
    if not st.session_state.get("go"):
        st.markdown('<div class="card"><h4>Your score will appear here</h4>'
                    "<p>Write a review, then press Predict score.</p></div>", unsafe_allow_html=True)
    elif not text.strip():
        st.info("Write a review first.")
    else:
        score = predict(text.strip())
        st.markdown(result_card(score), unsafe_allow_html=True)

if st.session_state.get("go") and text.strip():
    users = df[df["reviewer_type"] == "user"]["score_100"] / 10
    if score >= 5:
        st.markdown(f"**{(users >= score).mean():.0%}** of real user reviews score {score:.1f} or higher.")
    else:
        st.markdown(f"**{(users <= score).mean():.0%}** of real user reviews score {score:.1f} or lower.")
    st.markdown("#### Real reviews with a similar score")
    sims = similar_reviews(df, score, text)
    cards = []
    for _, r in sims.iterrows():
        snippet = html.escape(r["review"][:260] + ("..." if len(r["review"]) > 260 else ""))
        cards.append(f'<div class="rev" style="border-left-color:{SENT_COLOR[r["sentiment"]]}">'
                     f'<b>{r["score_100"] // 10}/10</b> <span>· {html.escape(str(r["platform"]))}</span>'
                     f'<br>{snippet}</div>')
    st.markdown(grid(*cards), unsafe_allow_html=True)
