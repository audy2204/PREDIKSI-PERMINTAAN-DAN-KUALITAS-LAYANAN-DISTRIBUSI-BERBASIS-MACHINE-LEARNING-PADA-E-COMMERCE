"""Shared layout, typography and card markup for the Olist dashboard."""

from __future__ import annotations

from contextlib import contextmanager
from html import escape
from pathlib import Path
from typing import Iterator

import streamlit as st


def _shared_css() -> str:
    css_path = Path(__file__).resolve().parents[1] / "assets" / "app.css"
    return css_path.read_text(encoding="utf-8")


def install_shared_styles(*, sidebar_open: bool = True) -> None:
    """Keep the compact rail and full navigation on the same page routes."""
    width, align, labels = ("14.75rem", "flex-start", "block") if sidebar_open else ("4rem", "center", "none")
    state = f":root{{--nav-width:{width};--nav-align:{align};--nav-labels:{labels};}}"
    st.markdown(f"<style>{_shared_css()}{state}</style>", unsafe_allow_html=True)


def style_chart(chart):
    """Presentation only. Keep the caller's data, encodings, scales and interactions."""
    font = "IBM Plex Sans"
    return (chart.properties(background="#ffffff")
            .configure(font=font)
            .configure_axis(labelFont=font, titleFont=font, labelColor="#505C69",
                            titleColor="#3B4652", titleFontWeight=500, labelFontSize=12,
                            titleFontSize=12, gridColor="#E8EBEE", gridWidth=1,
                            domain=False, tickSize=0, labelPadding=6, titlePadding=10)
            .configure_view(stroke=None)
            .configure_legend(labelColor="#354150", titleColor="#253040", labelFont=font,
                              labelFontSize=12, titleFont=font, symbolSize=75, padding=3))


def render_page_heading(title: str, description: str | None = None) -> None:
    """One title and optional context line per report."""
    description_html = f'<p class="olist-page-heading__description">{escape(description)}</p>' if description else ""
    st.markdown(
        '<header class="olist-page-heading">'
        f'<h1 class="olist-page-heading__title">{escape(title)}</h1>{description_html}</header>',
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, description: str | None = None) -> None:
    """Render a consistent section heading and optional supporting sentence."""
    description_html = f'<p class="olist-section-heading__description">{escape(description)}</p>' if description else ""
    st.markdown(
        '<header class="olist-section-heading">'
        f'<h2 class="olist-section-heading__title">{escape(title)}</h2>{description_html}</header>',
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, detail: str | None = None) -> None:
    """Render one shared KPI tile without interpreting its displayed values as HTML."""
    detail_html = f'<div class="olist-kpi__detail">{escape(detail)}</div>' if detail else ""
    st.markdown(
        '<article class="olist-kpi">'
        f'<div class="olist-kpi__label">{escape(label)}</div>'
        f'<div class="olist-kpi__value">{escape(value)}</div>{detail_html}</article>',
        unsafe_allow_html=True,
    )


def render_kpi_grid(items: list[tuple[str, str]]) -> None:
    """Render a responsive grid of non-interactive KPI cards."""
    cards = "".join(
        '<article class="olist-kpi">'
        f'<div class="olist-kpi__label">{escape(label)}</div>'
        f'<div class="olist-kpi__value">{escape(value)}</div></article>'
        for label, value in items
    )
    st.markdown(f'<div class="olist-kpi-grid">{cards}</div>', unsafe_allow_html=True)


@contextmanager
def chart_card(key: str, title: str, subtitle: str | None = None) -> Iterator[None]:
    """Provide a keyed chart surface and shared heading."""
    with st.container(key=f"ui-chart-{key}"):
        render_section_heading(title, subtitle)
        yield


def render_insight_card(title: str, body: str) -> None:
    """Render a compact shared insight surface."""
    st.markdown(
        '<article class="olist-insight-card">'
        f'<h3 class="olist-insight-card__title">{escape(title)}</h3>'
        f'<p class="olist-insight-card__body">{escape(body)}</p></article>',
        unsafe_allow_html=True,
    )
