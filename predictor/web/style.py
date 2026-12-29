"""El aspecto de la web: lo que no se puede poner en .streamlit/config.toml. Medidas en docs/estilo/linear.app.md."""
from html import escape

import streamlit as st

A, B = "#7281e8", "#d9730d"              # los mismos que chartCategoricalColors
LOGO = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 168 28" width="168" height="28">
<circle cx="14" cy="14" r="10" fill="#e5e5e6"/>
<path d="M6.6 7.6a10 10 0 0 1 0 12.8M21.4 7.6a10 10 0 0 0 0 12.8"
fill="none" stroke="#08090a" stroke-width="1.6"/>
<text x="34" y="19" font-family="Inter,'Segoe UI',sans-serif" font-size="15" font-weight="590"
letter-spacing="-.16" fill="#f7f8f8">Predictor ATP</text></svg>"""

CSS = """<style>
.stMainBlockContainer {max-width: 1120px; padding: 48px 32px 96px}
h1, h2, h3 {letter-spacing: -.012em}
[data-testid="stCaptionContainer"] {opacity: 1}
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p {color: #8a8f98}
[data-testid="stSidebarNavLink"] {border-radius: 6px; min-height: 32px; transition: background-color .15s cubic-bezier(.25,.46,.45,.94)}
[data-testid="stSidebarNavLink"] span {color: #8a8f98; font-size: 13px}
[data-testid="stSidebarNavLink"][aria-current="page"] span, [data-testid="stSidebarNavLink"]:hover span {color: #f7f8f8}
[data-testid="stSidebarNavLink"][aria-current="page"] {background: rgba(255,255,255,.08)}
[data-testid="stBaseButton-primary"] {background: #e5e5e6; border-color: #e5e5e6; color: #08090a; font-weight: 510}
[data-testid="stBaseButton-primary"]:is(:hover, :focus-visible) {background: #fff; border-color: #fff; color: #08090a}
[data-testid="stBaseButton-primary"]:disabled {background: #1c1c1f; border-color: #23252a; color: #8a8f98}
[data-testid="stMetric"] {background: #0f1011; border: 1px solid #23252a; border-radius: 8px; padding: 12px 16px}
[data-testid="stMetricLabel"] p {color: #8a8f98; font-size: 13px}
[data-testid="stMetricValue"] {font-size: 24px; font-weight: 590; letter-spacing: -.012em}
[data-testid="stMarkdownContainer"] table {width: 100%; font-size: 13px; font-variant-numeric: tabular-nums}
[data-testid="stMarkdownContainer"] :is(th, td) {border: 0; border-bottom: 1px solid #23252a; padding: 8px 12px 8px 0}
[data-testid="stMarkdownContainer"] th {color: #8a8f98; font-weight: 400}
.alert {display: flex; justify-content: space-between; align-items: center; gap: 24px; border: 1px solid #23252a; border-radius: 8px;
  background: #0f1011; padding: 12px 16px; margin-bottom: 8px; color: #d0d6e0; font-size: 15px}
.alert b {color: #f7f8f8; font-weight: 590}
.alert .more {text-align: right; white-space: nowrap}
.alert .more b {font-size: 19px; color: #4cc38a; font-variant-numeric: tabular-nums}
.note {color: #8a8f98; font-size: 13px; line-height: 1.5}
.duel {border: 1px solid #23252a; border-radius: 12px; background: #0f1011; padding: 24px; margin: 8px 0 24px}
.duel .names {display: flex; justify-content: space-between; gap: 24px; flex-wrap: wrap}
.duel .side:last-child {text-align: right}
.duel .who {color: #d0d6e0; font-size: 15px; display: flex; align-items: center; gap: 8px}
.duel .side:last-child .who {justify-content: flex-end}
@media (max-width: 640px) {.duel .side:last-child {text-align: left} .duel .side:last-child .who {justify-content: flex-start}}
.duel .dot {width: 8px; height: 8px; border-radius: 50%; flex: none}
.duel .big {font-size: 44px; font-weight: 590; letter-spacing: -.01em; line-height: 1.15; font-variant-numeric: tabular-nums}
.duel .bar {display: flex; gap: 2px; height: 8px; margin: 20px 0 12px}
.duel .bar i {display: block; border-radius: 4px}
</style>"""


def apply():
    """Se llama una vez en cada pasada, antes de pintar nada."""
    st.html(CSS)
    st.logo(LOGO, size="large")


def heading(title, text=None):
    st.header(title, anchor=False)
    if text:
        st.caption(text)


def number(x, digits=1, sign=""):
    """1234.5 -> '1.234,5'"""
    return f"{x:{sign},.{digits}f}".translate(str.maketrans(",.-", ".,−"))


MONTHS = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
DAYS = ["domingo", "lunes", "martes", "miércoles", "jueves", "viernes", "sábado"]
LOCALE = {"number": {"decimal": ",", "thousands": ".", "grouping": [3], "currency": ["", " €"]},
          "time": {"dateTime": "%A, %e de %B de %Y, %X", "date": "%d/%m/%Y", "time": "%H:%M:%S", "periods": ["AM", "PM"],
                   "days": DAYS, "shortDays": [d[:3] for d in DAYS], "months": MONTHS, "shortMonths": [m[:3] for m in MONTHS]}}


def chart(c):
    """Un gráfico de Altair con los números y las fechas en español."""
    st.altair_chart(c.configure(locale=LOCALE), width="stretch")


def duel(name_a, name_b, p, note):
    """Los dos jugadores, su probabilidad y una barra que los compara."""
    def side(name, q, color):
        return (f'<div class="side"><div class="who"><span class="dot" style="background:{color}"></span>{escape(name)}</div>'
                f'<div class="big">{number(100 * q)} %</div></div>')

    label = f"{name_a} {number(100 * p)} %, {name_b} {number(100 - 100 * p)} %"
    st.html(f'<div class="duel"><div class="names">{side(name_a, p, A)}{side(name_b, 1 - p, B)}</div>'
            f'<div class="bar" role="img" aria-label="{escape(label, quote=True)}"><i style="width:{100 * p:.2f}%;background:{A}"></i>'
            f'<i style="flex:1;background:{B}"></i></div><div class="note">{escape(note)}</div></div>')
