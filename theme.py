"""Tema gelap bergaya dashboard keamanan siber (terinspirasi CyFocus): latar hampir hitam,
kartu membulat, aksen hijau-lime, sidebar navigasi."""
import streamlit as st

BG, SURFACE, SURFACE2, BORDER = "#0B0F14", "#121820", "#18212B", "#222D3A"
ACCENT, TEXT, MUTED = "#C8F169", "#E6EDF3", "#8A97A8"
CLASS_COLORS = {"normal": "#C8F169", "murmur": "#4DD8E6", "extrahls": "#FFB454",
                "extrastole": "#FF6B8A", "artifact": "#8B93FF", "unlabelled": "#5B6675"}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', sans-serif; }}
.stApp {{ background: radial-gradient(1200px 500px at 85% -10%, rgba(200,241,105,.07), transparent 60%), {BG}; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1280px; }}
#MainMenu, footer {{ visibility: hidden; }}

/* sidebar */
section[data-testid="stSidebar"] {{ background: {SURFACE}; border-right: 1px solid {BORDER}; }}
section[data-testid="stSidebar"] .block-container {{ padding-top: 1.2rem; }}
.brand {{ display:flex; align-items:center; gap:.6rem; margin-bottom:1.4rem; }}
.brand .logo {{ width:34px; height:34px; border-radius:10px; background:{ACCENT}; color:#0B0F14;
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:1.05rem; }}
.brand .name {{ font-weight:700; font-size:1.1rem; letter-spacing:.2px; }}
.brand .tag {{ color:{MUTED}; font-size:.72rem; margin-top:-2px; }}
section[data-testid="stSidebar"] div[role="radiogroup"] {{ gap:.25rem; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {{
  background: transparent; border:1px solid transparent; border-radius:12px; padding:.55rem .8rem; width:100%;
  transition: all .15s; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {{ background:{SURFACE2}; }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {{
  background: rgba(200,241,105,.10); border-color: rgba(200,241,105,.35); }}
section[data-testid="stSidebar"] div[role="radiogroup"] > label > div:first-child {{ display:none; }}
section[data-testid="stSidebar"] div[role="radiogroup"] label p {{ font-size:.92rem; font-weight:500; }}
.side-note {{ color:{MUTED}; font-size:.75rem; line-height:1.5; border-top:1px solid {BORDER}; padding-top:.9rem; margin-top:1.2rem; }}

/* header halaman */
.page-title {{ font-size:1.7rem; font-weight:700; letter-spacing:-.3px; margin:0; }}
.page-sub {{ color:{MUTED}; font-size:.92rem; margin:.15rem 0 1.3rem; }}
.pill {{ display:inline-block; padding:.18rem .65rem; border-radius:999px; font-size:.72rem; font-weight:600;
  border:1px solid {BORDER}; color:{MUTED}; margin-right:.35rem; }}
.pill.live {{ color:{ACCENT}; border-color:rgba(200,241,105,.4); background:rgba(200,241,105,.08); }}

/* kartu */
div[data-testid="stVerticalBlockBorderWrapper"] {{ background:{SURFACE}; border:1px solid {BORDER} !important;
  border-radius:18px; padding:.35rem .5rem; }}
.card-title {{ font-weight:600; font-size:.98rem; margin-bottom:.1rem; }}
.card-sub {{ color:{MUTED}; font-size:.8rem; margin-bottom:.4rem; }}

/* KPI */
.kpi {{ background:{SURFACE}; border:1px solid {BORDER}; border-radius:18px; padding:1.05rem 1.2rem; height:100%; }}
.kpi.hot {{ background: linear-gradient(135deg, {ACCENT}, #9BD13A); border:none; color:#0B0F14; }}
.kpi .lab {{ font-size:.78rem; color:{MUTED}; font-weight:500; text-transform:uppercase; letter-spacing:.6px; }}
.kpi.hot .lab {{ color:rgba(11,15,20,.65); }}
.kpi .val {{ font-size:2.05rem; font-weight:700; letter-spacing:-.5px; line-height:1.15; margin-top:.2rem; }}
.kpi .sub {{ font-size:.8rem; color:{MUTED}; margin-top:.15rem; }}
.kpi.hot .sub {{ color:rgba(11,15,20,.7); }}

/* temuan */
.finding {{ background:{SURFACE}; border:1px solid {BORDER}; border-left:3px solid {ACCENT}; border-radius:14px;
  padding:.9rem 1.1rem; height:100%; }}
.finding.warn {{ border-left-color:#FFB454; }}
.finding.bad  {{ border-left-color:#FF6B8A; }}
.finding h4 {{ margin:0 0 .3rem; font-size:.95rem; }}
.finding p {{ margin:0; color:#B8C2CF; font-size:.85rem; line-height:1.55; }}

/* chip kelas & hasil prediksi */
.chip {{ display:inline-block; padding:.15rem .65rem; border-radius:999px; font-size:.78rem; font-weight:600; color:#0B0F14; }}
.pred-box {{ background:{SURFACE2}; border:1px solid {BORDER}; border-radius:16px; padding:1rem 1.2rem; }}
.pred-box .big {{ font-size:1.8rem; font-weight:700; font-family:'JetBrains Mono', monospace; }}
.step {{ display:flex; gap:.8rem; align-items:flex-start; padding:.55rem 0; }}
.step .n {{ min-width:28px; height:28px; border-radius:8px; background:rgba(200,241,105,.12); color:{ACCENT};
  display:flex; align-items:center; justify-content:center; font-weight:700; font-size:.85rem; }}
.step .t {{ font-size:.9rem; font-weight:600; }} .step .d {{ font-size:.8rem; color:{MUTED}; }}

/* widget */
.stTabs [data-baseweb="tab-list"] {{ gap:.3rem; border-bottom:1px solid {BORDER}; }}
.stTabs [data-baseweb="tab"] {{ background:transparent; border-radius:10px 10px 0 0; color:{MUTED}; }}
.stTabs [aria-selected="true"] {{ color:{ACCENT} !important; }}
.stButton > button {{ border-radius:12px; border:1px solid {BORDER}; background:{SURFACE2}; font-weight:600; }}
.stButton > button:hover {{ border-color:{ACCENT}; color:{ACCENT}; }}
.stButton > button[kind="primary"] {{ background:{ACCENT}; color:#0B0F14; border:none; }}
audio {{ width:100%; border-radius:12px; }}
div[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; }}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def page_header(title, sub, live=True):
    pill = '<span class="pill live">● LIVE</span>' if live else '<span class="pill">STATIC</span>'
    st.markdown(f'<div>{pill}</div><p class="page-title">{title}</p><p class="page-sub">{sub}</p>',
                unsafe_allow_html=True)


def kpi(label, value, sub="", hot=False):
    return (f'<div class="kpi {"hot" if hot else ""}"><div class="lab">{label}</div>'
            f'<div class="val">{value}</div><div class="sub">{sub}</div></div>')


def finding(title, text, kind=""):
    return f'<div class="finding {kind}"><h4>{title}</h4><p>{text}</p></div>'


def chip(label):
    return f'<span class="chip" style="background:{CLASS_COLORS.get(label, "#5B6675")}">{label}</span>'


def card_title(title, sub=""):
    st.markdown(f'<div class="card-title">{title}</div><div class="card-sub">{sub}</div>', unsafe_allow_html=True)


def style_fig(fig, height=340, legend=True):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color=TEXT, size=12),
        legend=dict(orientation="h", y=-0.18, bgcolor="rgba(0,0,0,0)"), showlegend=legend,
        xaxis=dict(gridcolor=BORDER, zeroline=False), yaxis=dict(gridcolor=BORDER, zeroline=False),
    )
    return fig
