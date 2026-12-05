"""Thành phần giao diện dùng chung: màu, CSS, thẻ chỉ số, theme biểu đồ Altair."""
from __future__ import annotations

from typing import cast

import altair as alt
import streamlit as st

# Bảng màu (palette tham chiếu, đã kiểm tra phân biệt được với người mù màu)
MAU = {
    "xanh": "#257de0",      # nhu cầu khôi phục / mô hình đề xuất
    "cam": "#f47230",       # cách nhập hiện tại (TB 7 ngày)
    "ngoc": "#00b894",      # dữ liệu mức 1
    "xam": "#9c9c9c",       # doanh số quan sát / mô hình thô
    "do": "#ec4647",        # hết hàng (trạng thái)
    "dam": "#1f3a5f",
    "chu": "#191919",
    "chu2": "#5f6368",
    "luoi": "#eceef1",
    "nen": "#f6f7f9",
}

CSS = """
<style>
html, body, [class*="css"] { font-family: "Segoe UI", "Inter", system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }
#MainMenu, footer, [data-testid="stAppDeployButton"] { visibility: hidden; display: none; }
h1, h2, h3 { color: #1f3a5f; letter-spacing: -0.01em; }
section[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid #eceef1; }

/* Banner đầu trang */
.hero { background: linear-gradient(120deg, #1f3a5f 0%, #24548f 55%, #257de0 100%); color: #fff;
        border-radius: 18px; padding: 26px 30px 22px; margin-bottom: 18px; }
.hero h1 { color: #fff; font-size: 1.75rem; margin: 0 0 6px; line-height: 1.25; }
.hero p { color: #e3ecf8; margin: 0; font-size: 1.0rem; }
.chips { margin-top: 14px; display: flex; gap: 8px; flex-wrap: wrap; }
.chip { background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.25); color: #fff;
        padding: 3px 11px; border-radius: 999px; font-size: .82rem; }

/* Tiêu đề trang con */
.page-head { margin: 0 0 14px; }
.page-head .eyebrow { color: #257de0; font-weight: 600; font-size: .8rem; text-transform: uppercase; letter-spacing: .06em; }
.page-head h2 { margin: 2px 0 2px; font-size: 1.55rem; }
.page-head p { color: #5f6368; margin: 0; }

/* Thẻ chỉ số */
.kpi { background: #fff; border: 1px solid #eceef1; border-radius: 14px; padding: 14px 16px 12px;
       box-shadow: 0 1px 2px rgba(16,24,40,.04); height: 100%; }
.kpi-label { color: #5f6368; font-size: .82rem; font-weight: 500; }
.kpi-value { color: #191919; font-size: 1.85rem; font-weight: 700; line-height: 1.2; margin-top: 2px; }
.kpi-sub { color: #5f6368; font-size: .8rem; margin-top: 4px; }
.pill { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: .76rem; font-weight: 600; margin-top: 6px; }
.pill.tot { background: #e7f6ec; color: #0a6b1f; }
.pill.xau { background: #fdecec; color: #b42318; }
.pill.trung { background: #eef1f5; color: #44505c; }

/* Thẻ bước quy trình */
.step { background: #fff; border: 1px solid #eceef1; border-radius: 14px; padding: 16px 18px; height: 100%; }
.step .num { display: inline-block; width: 26px; height: 26px; border-radius: 50%; background: #257de0; color: #fff;
             text-align: center; line-height: 26px; font-weight: 700; font-size: .85rem; margin-right: 8px; }
.step .t { font-weight: 700; color: #1f3a5f; }
.step .big { font-size: 1.5rem; font-weight: 700; color: #191919; margin: 8px 0 2px; }
.step .d { color: #5f6368; font-size: .86rem; }

/* Huy hiệu đối chiếu số liệu */
.badge { display: inline-flex; align-items: center; gap: 6px; padding: 5px 12px; border-radius: 999px;
         font-size: .8rem; font-weight: 600; }
.badge.ok { background: #e7f6ec; color: #0a6b1f; border: 1px solid #bfe5cb; }
.badge.no { background: #fdecec; color: #b42318; border: 1px solid #f5c2c0; }
.note { color: #5f6368; font-size: .84rem; }
.callout { background: #eef5fd; border-left: 4px solid #257de0; border-radius: 8px; padding: 10px 14px; color: #1f3a5f;
           font-size: .92rem; margin: 6px 0 10px; }
.callout.warn { background: #fff6e6; border-left-color: #f2a600; color: #5c4400; }
div[data-testid="stDataFrame"] { border-radius: 12px; overflow: hidden; }
</style>
"""


def ap_dung():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(tieu_de: str, mo_ta: str, chips: list[str]):
    c = "".join(f'<span class="chip">{x}</span>' for x in chips)
    st.markdown(f'<div class="hero"><h1>{tieu_de}</h1><p>{mo_ta}</p><div class="chips">{c}</div></div>',
                unsafe_allow_html=True)


def dau_trang(nhan: str, tieu_de: str, mo_ta: str = ""):
    st.markdown(f'<div class="page-head"><div class="eyebrow">{nhan}</div><h2>{tieu_de}</h2><p>{mo_ta}</p></div>',
                unsafe_allow_html=True)


def kpi(nhan: str, gia_tri: str, phu: str = "", pill: str = "", tone: str = "trung") -> str:
    p = f'<div><span class="pill {tone}">{pill}</span></div>' if pill else ""
    s = f'<div class="kpi-sub">{phu}</div>' if phu else ""
    return f'<div class="kpi"><div class="kpi-label">{nhan}</div><div class="kpi-value">{gia_tri}</div>{s}{p}</div>'


def hang_kpi(the: list[str]):
    for col, h in zip(st.columns(len(the)), the):
        col.markdown(h, unsafe_allow_html=True)


def buoc(so_: int, tieu_de: str, lon: str, mo_ta: str) -> str:
    return (f'<div class="step"><span class="num">{so_}</span><span class="t">{tieu_de}</span>'
            f'<div class="big">{lon}</div><div class="d">{mo_ta}</div></div>')


def huy_hieu(khop: bool, run_id: str, n: int | None = None):
    if khop:
        txt = f"✓ Khớp kết quả kiểm định · run {run_id}" + (f" · {n:,} dòng".replace(",", ".") if n else "")
        st.markdown(f'<span class="badge ok">{txt}</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span class="badge no">✗ Số liệu KHÔNG khớp file kết quả – cần chạy lại pipeline</span>',
                    unsafe_allow_html=True)


def ghi_chu(text: str, loai: str = ""):
    st.markdown(f'<div class="callout {loai}">{text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------- theme Altair
@alt.theme.register("frn", enable=True)
def _theme():
    # cast: giá trị màu lấy từ dict MAU (str) – stub của Altair đòi LiteralString nên chỉ khai báo kiểu, không đổi gì khi chạy
    return cast(alt.theme.ThemeConfig, {
        "config": {
            "background": "transparent",
            "font": "Segoe UI",
            "view": {"stroke": None},
            "axis": {"labelColor": MAU["chu2"], "titleColor": MAU["chu2"], "titleFontWeight": 500,
                     "gridColor": MAU["luoi"], "domainColor": "#d0d4da", "tickColor": "#d0d4da",
                     "labelFontSize": 11, "titleFontSize": 11.5},
            "legend": {"labelColor": MAU["chu"], "titleColor": MAU["chu2"], "orient": "top", "labelFontSize": 11.5, "labelLimit": 360,
                       "titleFontSize": 11, "symbolSize": 90},
            "title": {"color": MAU["chu"], "fontSize": 14, "fontWeight": 600, "anchor": "start", "offset": 10},
            "line": {"strokeWidth": 2},
            "bar": {"cornerRadiusEnd": 4},
        }
    })


def bieu_do(chart, chieu_cao: int = 300):
    st.altair_chart(chart.properties(height=chieu_cao), width="stretch", theme=None)


if __name__ == "__main__":  # bấm Run trực tiếp: module giao diện dùng chung, không có trang riêng
    import sys
    import io as _io2

    if isinstance(sys.stdout, _io2.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("giao_dien.py: màu, CSS và theme biểu đồ dùng chung cho web app (không có trang riêng).")
    print("  → Mở web app: bấm Run trên app/app.py  (hoặc: streamlit run app/app.py)")
