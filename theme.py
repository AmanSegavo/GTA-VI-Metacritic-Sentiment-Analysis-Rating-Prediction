"""Shared look for the GTA VI app: paths, palette, CSS and chart helpers."""
import base64
import io
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
WALLPAPER = ROOT / "assets" / "gta6_wallpaper.jpg"
LOGO = ROOT / "assets" / "gta6_logo.png"
DATA = ROOT / "gta6_clean_data.csv"
MODEL = ROOT / "gta6_rating_model.keras"

# Vice City palette, taken from the wallpaper's sunset
TEXT, MUTED, GRID, INK = "#f4eefc", "#b9a9d6", "#4b3a73", "#1a0d38"
PINK, ORANGE = "#ff4fa3", "#ff9a3c"
ORDER = ["negatif", "netral", "positif"]
SENT_COLOR = {"negatif": "#ff5c7a", "netral": "#ffc247", "positif": "#3be8b0"}
SENT_LABEL = {"negatif": "Negative", "netral": "Neutral", "positif": "Positive"}
CAT = ["#60a5fa", "#c084fc"]  # two-category charts (platform, reviewer type, language)

CSS = """
<style>
.stApp{background:radial-gradient(1200px 600px at 85% -10%,#4a1d7a 0%,#1a0d38 45%,#0d0620 100%);}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#24104a,#12082a);}
.hero-img{width:100%;max-width:760px;display:block;border-radius:18px;
          box-shadow:0 10px 40px rgba(255,79,163,.28);}
.hero-title{font-size:2.1rem;font-weight:800;line-height:1.1;margin:0 0 .5rem;
            background:linear-gradient(90deg,#ff4fa3,#ff9a3c);
            -webkit-background-clip:text;background-clip:text;color:transparent;}
.hero-sub{color:#b9a9d6;margin-bottom:1rem;}
.kpi{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
     border-radius:14px;padding:10px 14px;margin-bottom:10px;}
.kpi b{display:block;font-size:1.5rem;color:#fff;}
.kpi span{font-size:.8rem;color:#b9a9d6;}
.card{background:rgba(255,255,255,.06);border:1px solid rgba(255,255,255,.12);
      border-radius:16px;padding:16px 18px;height:100%;}
.card h4{margin:.3rem 0 .4rem;color:#fff;font-size:1.05rem;}
.card p{color:#b9a9d6;font-size:.9rem;margin:0;line-height:1.5;}
.step{display:inline-block;width:28px;height:28px;line-height:28px;text-align:center;border-radius:50%;
      background:linear-gradient(135deg,#ff4fa3,#ff9a3c);color:#1a0d38;font-weight:800;}
.score{font-size:4.2rem;font-weight:800;line-height:1;margin:.2rem 0 .6rem;
       background:linear-gradient(90deg,#ff4fa3,#ff9a3c);
       -webkit-background-clip:text;background-clip:text;color:transparent;}
.score small{font-size:1.4rem;color:#b9a9d6;-webkit-text-fill-color:#b9a9d6;}
.chip{display:inline-block;padding:4px 14px;border-radius:999px;font-weight:700;color:#1a0d38;}
.meter{position:relative;height:12px;border-radius:8px;margin:22px 0 6px;
       background:linear-gradient(90deg,#ff5c7a 0%,#ff5c7a 35%,#ffc247 52%,#ffc247 68%,#3be8b0 85%,#3be8b0 100%);}
.pin{position:absolute;top:-5px;width:22px;height:22px;margin-left:-11px;border-radius:50%;
     background:#fff;border:4px solid #1a0d38;box-shadow:0 0 0 2px #fff;}
.scale{display:flex;justify-content:space-between;color:#b9a9d6;font-size:.75rem;}
.hint{color:#b9a9d6;font-size:.85rem;margin-top:.8rem;}
.rev{border-left:4px solid #c084fc;background:rgba(255,255,255,.05);border-radius:0 12px 12px 0;
     padding:10px 14px;color:#e6dcf7;font-size:.9rem;line-height:1.5;height:100%;}
.rev b{color:#fff;}
.rev span{color:#b9a9d6;font-size:.8rem;}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:1rem;margin:.5rem 0 1rem;}
.grid .kpi{margin-bottom:0;}
.grid.kpis{grid-template-columns:repeat(auto-fit,minmax(150px,1fr));}
.grid.tight{grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:.7rem;margin:0;}
.block-container,[data-testid="stMainBlockContainer"]{max-width:1280px;}
.hero{display:flex;flex-wrap:wrap;gap:1.2rem 2rem;align-items:center;margin-bottom:.5rem;}
.hero-media{flex:3 1 340px;min-width:0;}
.hero-text{flex:2 1 300px;min-width:0;}
[data-testid="stHorizontalBlock"]{flex-wrap:wrap;}
[data-testid="stColumn"],[data-testid="column"]{min-width:min(100%,340px) !important;}
@media (max-width:640px){
.block-container,[data-testid="stMainBlockContainer"]{padding:3.5rem 1rem 2rem;}
.hero-title{font-size:1.6rem;}
.score{font-size:3.4rem;}
.kpi b{font-size:1.25rem;}
}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


@st.cache_data
def b64(path):
    return base64.b64encode(Path(path).read_bytes()).decode()


@st.cache_data
def load_data():
    df = pd.read_csv(DATA)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def wallpaper_html():
    return f'<img class="hero-img" src="data:image/jpeg;base64,{b64(WALLPAPER)}">' if WALLPAPER.exists() else ""


def grid(*items, cls=""):
    return f'<div class="grid {cls}">' + "".join(items) + "</div>"


def hero(title, sub, extra="", image_first=True):
    media = f'<div class="hero-media">{wallpaper_html()}</div>'
    text = (f'<div class="hero-text"><div class="hero-title">{title}</div>'
            f'<div class="hero-sub">{sub}</div>{extra}</div>')
    return f'<div class="hero">{media + text if image_first else text + media}</div>'


def kpi(label, value):
    return f'<div class="kpi"><b>{value}</b><span>{label}</span></div>'


def sidebar_brand():
    if LOGO.exists():
        st.sidebar.image(str(LOGO), width=190)
    st.sidebar.caption("Graded Challenge 7 · Hacktiv8 FTDS-RMT-061")


# ---------------------------------------------------------------- charts
def new_fig(w=4.6, h=3.1, grid="y"):
    fig, ax = plt.subplots(figsize=(w, h))
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    ax.tick_params(colors=MUTED, labelsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color="white", alpha=0.08)
    return fig, ax


def show(fig, ax, title, xlabel="", ylabel="", legend=None):
    ax.set_title(title, color=TEXT, loc="left", fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=11)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=11)
    if legend is not None:
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=10, **legend)
    fig.tight_layout()
    buf = io.BytesIO()  # st.pyplot no longer takes savefig options, so render the PNG ourselves
    fig.savefig(buf, format="png", transparent=True, dpi=170, bbox_inches="tight")
    plt.close(fig)
    st.image(buf)
