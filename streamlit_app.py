"""GTA VI Metacritic: sentiment analysis and rating prediction (Streamlit entry point).

Pages live in pages/ (EDA and Prediction); this file sets up the shared look and the Home page.
"""
import streamlit as st

import theme

st.set_page_config(page_title="GTA VI Review Analyzer", page_icon="🌴", layout="wide")
theme.inject_css()

# Test-set MAE from the notebook (Chapters 8 and 9). Model 5 is the one saved for deployment.
MODELS = [
    ("Naive (train mean)", 4.141, "#6b5a94"),
    ("Model 1 (baseline)", 1.528, theme.CAT[0]),
    ("Model 2 (baseline)", 1.569, theme.CAT[0]),
    ("Model 3a (Conv1D)", 1.550, theme.CAT[0]),
    ("Model 3b (Conv1D, wide)", 1.528, theme.CAT[0]),
    ("Model 3c (Conv1D, small)", 1.631, theme.CAT[0]),
    ("Model 4a (BiGRU)", 1.611, theme.CAT[0]),
    ("Model 4b (BiGRU, large)", 1.567, theme.CAT[0]),
    ("Model 5 (multi-branch, deployed)", 1.533, theme.PINK),
]

def card(title, body, step=None):
    badge = f'<span class="step">{step}</span>' if step else ""
    return f'<div class="card">{badge}<h4>{title}</h4><p>{body}</p></div>'


def model_chart():
    fig, ax = theme.new_fig(7.5, 3.8, grid="x")
    names, vals, colors = zip(*MODELS[::-1])
    ax.barh(names, vals, color=colors, height=0.6)
    for y, v in enumerate(vals):
        ax.text(v + 0.05, y, f"{v:.2f}", va="center", color=theme.TEXT, fontsize=11)
    ax.set_xlim(0, MODELS[0][1] * 1.15)
    theme.show(fig, ax, "Test error by model (MAE, lower is better)", "Score points (0-10 scale)")


def home():
    users = theme.load_data().query("reviewer_type == 'user'")
    extreme = users["score_100"].isin([0, 100]).mean()

    text, img = st.columns([2, 3], gap="large")
    with text:
        st.markdown(
            '<div class="hero-title">GTA VI Reviews<br>Sentiment and Rating Prediction</div>'
            '<div class="hero-sub">What do players really think? Explore thousands of Metacritic '
            "reviews, then let a neural network turn any review text into a 0 to 10 score.</div>",
            unsafe_allow_html=True)
        st.page_link("pages/1_EDA.py", label="Explore the data", icon="📊")
        st.page_link("pages/2_Prediction.py", label="Predict a review's score", icon="🎯")
    with img:
        st.markdown(theme.wallpaper_html(), unsafe_allow_html=True)

    st.write("")
    st.markdown(theme.grid(
        theme.kpi("User reviews analyzed", f"{len(users):,}"),
        theme.kpi("Scores of exactly 0 or 10", f"{extreme:.0%}"),
        theme.kpi("Model test error (MAE)", "1.53"),
        theme.kpi("Naive baseline error (MAE)", "4.14"),
    ), unsafe_allow_html=True)

    st.markdown("### About the project")
    st.markdown(theme.grid(
        card("Why the text matters",
             "Metacritic user scores are polarized, so the score alone says little about what players "
             "liked or disliked. The review text carries that information."),
        card("The data",
             "Critic and user reviews for PS5 and Xbox Series X, collected with OmkarCloud and RapidAPI. "
             f"{len(users):,} user reviews remain after cleaning."),
        card("The goal",
             "Predict the 0 to 10 score implied by a review. Teams can read sentiment quickly and spot "
             "reviews whose text and score do not match."),
    ), unsafe_allow_html=True)

    st.markdown("### How the model works")
    st.markdown(theme.grid(
        card("Read the text", "The raw review goes in. A text vectorizer keeps the 10,000 most common "
             "words and turns each review into 300 word ids.", 1),
        card("Find patterns", "A Conv1D network scans windows of words, so phrases like 'worth the wait' "
             "or 'full of bugs' push the score up or down.", 2),
        card("Predict the score", "The output is one number from 0 to 10, which the Prediction page also "
             "labels as negative, neutral or positive.", 3),
    ), unsafe_allow_html=True)

    st.write("")
    model_chart()
    # streamlit_app.py baris 86, caption di bawah chart
st.caption("All eight networks cut the naive error by more than half and land within about 0.1 MAE "
           "of each other. Model 5 had the best validation error among the improved models, so it "
           "is the one saved in gta6_rating_model.keras.")


nav = st.navigation([
    st.Page(home, title="Home", icon="🏠", default=True),
    st.Page("pages/1_EDA.py", title="EDA", icon="📊"),
    st.Page("pages/2_Prediction.py", title="Prediction", icon="🎯"),
])
theme.sidebar_brand()
nav.run()
