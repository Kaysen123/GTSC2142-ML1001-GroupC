from base64 import b64encode
from functools import lru_cache
from html import escape
from pathlib import Path

import streamlit as st

ASSETS = Path(__file__).with_name("assets")

PLAN_LABELS = {
    "按已知数据计算的估算值": "Calculated from the listed foods and quantities",
    "Nutrition5k 每克营养表": "Nutrition5k per-gram data",
    "用户历史确认整餐": "Previously logged meal",
    "历史确认餐食；按整餐份数换算，仍是估算": "Estimate based on servings of a previously logged meal",
}


def apply_style():
    st.html("<style>" + (ASSETS / "style.css").read_text(encoding="utf-8") + "</style>")


def brand():
    st.html('<div class="nv-brand"><span class="nv-brand-mark">N</span>NutriVision AI</div>')


@lru_cache(maxsize=1)
def example_image():
    return b64encode((ASSETS / "example-lunch.jpg").read_bytes()).decode("ascii")


def example_plate():
    st.html(f'<figure class="nv-example"><img src="data:image/jpeg;base64,{example_image()}" '
            'alt="Example plate with rice, chicken, greens and tomato scrambled eggs"><figcaption>Example plate</figcaption></figure>')


def page_heading(title, description):
    st.title(title)
    st.caption(description)


def ingredient_chips(names):
    if names:
        chips = "".join(f'<span class="nv-chip">{escape(name)}</span>' for name in names)
        st.html(f'<div class="nv-chips">{chips}</div>')


def open_page(page):
    st.session_state.navigation = page
