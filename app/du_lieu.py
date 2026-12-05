"""Đọc dữ liệu và tính chỉ số cho web app.

Nguyên tắc: app KHÔNG có số nào gõ tay. Mọi con số đều đọc từ results/ (kết quả pipeline) hoặc
tính lại từ dự báo đã lưu, rồi đối chiếu với file kết quả kiểm định (results/p4_ket_qua_full.json).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from frn import newsvendor  # noqa: E402

RES = ROOT / "results"
APP = RES / "app"
DB = ROOT / "warehouse" / "freshretail.duckdb"

MO_HINH = {  # cột dự báo → tên hiển thị
    "last7_raw": "Trung bình 7 ngày (cách hiện tại)",
    "snaive_raw": "Cùng thứ tuần trước",
    "lgbm_raw": "LightGBM – doanh số thô",
    "lgbm_l1": "LightGBM – không có dữ liệu hết hàng (mức 1)",
    "lgbm_profile": "LightGBM – khôi phục theo tỷ trọng giờ",
    "lgbm_rec": "LightGBM – khôi phục kết hợp (đề xuất)",
}
TY_LE = {"1:1": (1.0, 0.500), "1:2": (2.0, 0.667), "1:4": (4.0, 0.800)}  # Co:Cu → (Cu, phân vị)
CHINH_SACH = {
    "a": ("Nhập theo TB 7 ngày (hiện tại)", "last7_raw"),
    "b": ("Newsvendor – doanh số thô", "raw"),
    "d": ("Newsvendor – không có dữ liệu hết hàng", "l1"),
    "c": ("Newsvendor – nhu cầu khôi phục (đề xuất)", "rec"),
}
SB_TEN = {"deu": "Đều", "that_thuong": "Thất thường", "gian_doan": "Gián đoạn", "cuc_bo": "Cục bộ"}
TOC_DO_TEN = {1: "Bán chậm nhất", 2: "Bán chậm", 3: "Bán khá", 4: "Bán nhanh nhất"}


# ----------------------------------------------------------------------------- định dạng số kiểu Việt Nam
def so(x: float, d: int = 0) -> str:
    s = f"{x:,.{d}f}"
    return s.replace(",", "X").replace(".", ",").replace("X", ".")


def pt(x: float, d: int = 1, dau: bool = False) -> str:
    s = so(abs(x) * 100 if dau else x * 100, d) + "%"
    return (("+" if x >= 0 else "−") + s) if dau else s


# ----------------------------------------------------------------------------- nạp dữ liệu (có cache)
def co_du_lieu() -> bool:
    return all((APP / f"{f}.parquet").exists() for f in ["chuoi", "ngay_train", "du_bao", "cua_hang", "gio_cua_hang"])


@st.cache_data(show_spinner=False)
def chuoi() -> pd.DataFrame:
    return pd.read_parquet(APP / "chuoi.parquet")


@st.cache_data(show_spinner=False)
def cua_hang() -> pd.DataFrame:
    return pd.read_parquet(APP / "cua_hang.parquet")


@st.cache_data(show_spinner=False)
def gio_cua_hang() -> pd.DataFrame:
    return pd.read_parquet(APP / "gio_cua_hang.parquet")


@st.cache_data(show_spinner=False)
def gio_toan_chuoi() -> pd.DataFrame:
    return pd.read_parquet(APP / "gio_toan_chuoi.parquet")


@st.cache_data(show_spinner=False)
def dq() -> pd.DataFrame:
    return pd.read_parquet(APP / "dq.parquet")


@st.cache_data(show_spinner="Đang nạp dự báo…")
def du_bao() -> pd.DataFrame:
    d = pd.read_parquet(APP / "du_bao.parquet")
    d["dt"] = pd.to_datetime(d["dt"])
    return d


@st.cache_data(show_spinner=False, max_entries=30)
def ngay_cua_hang(store_id: int) -> pd.DataFrame:
    """90 ngày train của một cửa hàng (lọc bằng DuckDB, không nạp cả 4,5 triệu dòng)."""
    f = (APP / "ngay_train.parquet").as_posix()
    d = duckdb.execute(f"SELECT * FROM read_parquet('{f}') WHERE store_id = ?", [int(store_id)]).df()
    d["dt"] = pd.to_datetime(d["dt"])
    return d


@st.cache_data(show_spinner=False, max_entries=200)
def gio_mot_ngay(series: int, ngay: str) -> pd.DataFrame | None:
    """Doanh số và trạng thái hết hàng từng giờ (6..21) của một chuỗi trong một ngày.

    Mở kho CHỈ trong lúc truy vấn rồi đóng ngay: DuckDB không cho ghi khi còn chương trình khác đang mở kho,
    nên nếu app giữ kết nối suốt đời thì mọi bước pipeline (p1–p5) sẽ bị khóa khi app đang chạy.
    """
    f = APP / "gio_ngay.parquet"
    if f.exists():  # bản gọn do app/chuan_bi_du_lieu.py xuất – dùng được cả khi không có kho (Streamlit Cloud)
        r = duckdb.execute(f"SELECT doanh_so, het_hang FROM read_parquet('{f.as_posix()}') WHERE series = ? AND dt = ?::DATE",
                           [int(series), ngay]).fetchall()
    else:
        try:
            with duckdb.connect(str(DB), read_only=True) as con:
                r = con.execute("SELECT hours_sale[7:22], hours_so[7:22] FROM silver.hourly WHERE series_id = ? AND date = ?::DATE",
                                [int(series), ngay]).fetchall()
        except duckdb.Error:  # kho đang được pipeline ghi, hoặc không có kho → tạm không có biểu đồ theo giờ
            return None
    if not r:
        return None
    sale, so_ = r[0]
    return pd.DataFrame({"gio": range(6, 22), "doanh_so": [float(v) for v in sale], "het_hang": list(so_)})


@st.cache_data(show_spinner=False)
def tong_quan_train() -> dict:
    f = (APP / "ngay_train.parquet").as_posix()
    r = duckdb.execute(f"""SELECT avg((so_hours > 0)::INT), sum(lost) / sum(demand_rec), sum(lost), count(DISTINCT series),
                              count(DISTINCT store_id), count(*) FROM read_parquet('{f}')""").fetchall()[0]
    return dict(zip(["ty_le_ngay_het_hang", "ty_le_nhu_cau_mat", "nhu_cau_mat", "so_chuoi", "so_cua_hang", "so_dong"], r))


@st.cache_data(show_spinner=False)
def ket_qua() -> dict:
    p4 = json.loads((RES / "p4_ket_qua_full.json").read_text(encoding="utf-8"))
    e1 = json.loads((RES / "e1_compare_full_seed2026.json").read_text(encoding="utf-8"))
    return {"p4": p4, "e1": e1}


# ----------------------------------------------------------------------------- chỉ số
def wape(p, y) -> float:
    return float(np.abs(p - y).sum() / y.sum()) if y.sum() > 0 else np.nan


def wpe(p, y) -> float:
    return float((p - y).sum() / y.sum()) if y.sum() > 0 else np.nan


def mape(p, y) -> float:
    m = y > 0
    return float(np.mean(np.abs(p[m] - y[m]) / y[m])) if m.any() else np.nan


def bang_chi_so(d: pd.DataFrame, cot=tuple(MO_HINH)) -> pd.DataFrame:
    """WAPE / WPE / MAPE trên các dòng ĐỦ HÀNG của d."""
    d = d[d.so_hours == 0]
    y = d.sale_obs.to_numpy(np.float64)
    rows = [{"ma": c, "Mô hình": MO_HINH[c], "WAPE": wape(d[c].to_numpy(np.float64), y),
             "WPE": wpe(d[c].to_numpy(np.float64), y), "MAPE": mape(d[c].to_numpy(np.float64), y)} for c in cot]
    return pd.DataFrame(rows).assign(n=len(d))


def luong_nhap(d: pd.DataFrame, nguon: str, ty_le: str | None, tau: float | None = None) -> np.ndarray:
    """Lượng nhập theo chính sách. ty_le ∈ TY_LE dùng đúng cột phân vị như báo cáo; ngược lại nội suy theo tau."""
    if nguon == "last7_raw":
        return d["last7_raw"].to_numpy(np.float64)
    if ty_le in TY_LE:
        return d[f"lgbm_q{TY_LE[ty_le][1]:.3f}_{nguon}"].to_numpy(np.float64)
    q = {a: d[f"lgbm_q{a:.3f}_{nguon}"].to_numpy(np.float64) for a in (0.5, 0.667, 0.8)}
    if tau is None:
        raise ValueError("Cần tau (phân vị mục tiêu) khi ty_le không thuộc TY_LE")
    return newsvendor.order_from_quantiles(q, cu=tau, co=1 - tau)


def mo_phong(d: pd.DataFrame, ty_le: str | None, cu: float, tau: float | None = None) -> pd.DataFrame:
    """So sánh 4 chính sách trên các ngày ĐỦ HÀNG (nhu cầu thật quan sát được) – giống mục 5.4 báo cáo."""
    d = d[d.so_hours == 0]
    y = d.sale_obs.to_numpy(np.float64)
    rows = []
    for k, (ten, nguon) in CHINH_SACH.items():
        r = newsvendor.simulate(luong_nhap(d, nguon, ty_le, tau), y, cu, 1.0)
        rows.append({"ma": k, "Chính sách": ten, "Chi phí": r["cost"], "Đáp ứng nhu cầu": r["fill_rate"],
                     "Hàng thừa": r["leftover_rate"]})
    out = pd.DataFrame(rows)
    out["Chi phí so với hiện tại"] = out["Chi phí"] / out.loc[out.ma == "a", "Chi phí"].iloc[0]
    return out


@st.cache_data(show_spinner="Đang kiểm tra số liệu toàn chuỗi…")
def kiem_dinh_toan_chuoi() -> dict:
    """Tính lại các chỉ số toàn chuỗi từ dự báo đã lưu và đối chiếu với file kết quả của pipeline."""
    d = du_bao()
    kq = ket_qua()["p4"]
    cs = bang_chi_so(d)
    lech = max(abs(r.WAPE - kq["accuracy"][r.ma]["WAPE"]) for r in cs.itertuples())
    nv = {k: mo_phong(d, k, cu) for k, (cu, _) in TY_LE.items()}
    ten_json = {"a": "a_trung_binh_7_ngay", "b": "b_newsvendor_tho", "c": "c_newsvendor_khoi_phuc", "d": "d_newsvendor_muc1"}
    lech_nv = max(abs(r["Chi phí so với hiện tại"] - kq["newsvendor"][k][ten_json[r.ma]]["cost_vs_a"])
                  for k, t in nv.items() for _, r in t.iterrows())
    return {"chi_so": cs, "newsvendor": nv, "khop": bool(lech < 1e-4 and lech_nv < 1e-4),
            "lech": max(lech, lech_nv), "run_id": kq["run_id"], "n": int(cs.n.iloc[0])}


if __name__ == "__main__":  # bấm Run trực tiếp: module dữ liệu của web app → kiểm tra dữ liệu app đã sẵn sàng chưa
    import io as _io2

    if isinstance(sys.stdout, _io2.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("du_lieu.py: module nạp dữ liệu cho web app (không có giao diện riêng).")
    print(f"  {'✓ Dữ liệu app đã sẵn sàng' if co_du_lieu() else '✗ Chưa có dữ liệu app – chạy: python app/chuan_bi_du_lieu.py'}")
    print("  → Mở web app: bấm Run trên app/app.py  (hoặc: streamlit run app/app.py)")
