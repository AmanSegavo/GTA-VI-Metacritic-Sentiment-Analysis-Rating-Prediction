"""Prediction page: paste a review, get the predicted Metacritic user score (0-10)."""
import html
import zlib

import numpy as np
import streamlit as st

from theme import MODEL, SENT_COLOR, SENT_LABEL, grid, inject_css, load_data

inject_css()  # also here: a direct link to this page on a cold server skips streamlit_app.py

TEST_MAE = 1.53  # test-set MAE of the saved model (notebook, Chapter 9)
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


def known_share(text):
    """Share of the review's words (first 300) that are in the model's 10,000-word vocabulary."""
    import tensorflow as tf
    layer = next(l for l in load_model().layers if isinstance(l, tf.keras.layers.TextVectorization))
    ids = layer(tf.constant([text])).numpy().ravel()  # 0 = padding, 1 = unknown word
    total = int((ids > 0).sum())
    return int((ids > 1).sum()) / total if total else 1.0


def sentiment_of(score):
    return "negatif" if score < 4.5 else "netral" if score < 7.5 else "positif"


def use_example():
    name = st.session_state.get("example")
    if name:
        st.session_state["review"] = EXAMPLES[name]
        st.session_state["go"] = True


def result_card(score, known):
    key = sentiment_of(score)
    low = '<span class="chip" style="background:#6b5a94;color:#fff;margin-left:6px">Low confidence</span>' if known < 0.5 else ""
    return (
        '<div class="card">'
        '<div class="hero-sub" style="margin-bottom:0">Predicted user score</div>'
        f'<div class="score">{score:.1f}<small> / 10</small></div>'
        f'<span class="chip" style="background:{SENT_COLOR[key]}">{SENT_LABEL[key]}</span>{low}'
        f'<div class="meter"><div class="pin" style="left:{score * 10:.1f}%"></div></div>'
        '<div class="scale"><span>0</span><span>5</span><span>10</span></div>'
        f'<div class="hint">Words the model knows: {known:.0%}<br>'
        f'Typical error: about {TEST_MAE} points (test MAE).</div>'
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
    st.button("Predict score", type="primary", on_click=lambda: st.session_state.update(go=True))
    st.radio("Or try an example", list(EXAMPLES), index=None, horizontal=True, key="example",
             on_change=use_example)

with right:
    if not st.session_state.get("go"):
        st.markdown('<div class="card"><h4>Your score will appear here</h4>'
                    "<p>Write a review, then press Predict score.</p></div>", unsafe_allow_html=True)
    elif not text.strip():
        st.info("Write a review first.")
    else:
        score = predict(text.strip())
        known = known_share(text.strip())
        st.markdown(result_card(score, known), unsafe_allow_html=True)
        if known < 0.5:
            st.warning("The model does not know most of the words in this review. It was trained mostly "
                       "on English, Spanish and Portuguese, so treat this score as a guess.")
        elif known < 0.75:
            st.info("The model does not know some of the words here, so this score may be less reliable.")

if st.session_state.get("go") and text.strip() and known >= 0.5:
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

st.caption("This model is predominantly trained on English datasets, with a significantly smaller portion of non-English data. It performs best on English, Spanish, and Portuguese, fairly on French and German, and has limited capability in other languages like Indonesian. Because non-English training data is scarce, outputs with low confidence scores can be unreliable and misleading (test error: ~1.4 points for English vs. ~2.0 for other languages ), Additionally, even in English, the model struggles to interpret extreme positive or negative sarcasm, irony, and figurative metaphors, which may cause it to mispredict the actual sentiment score.")
