"""Web app hỗ trợ quản lý cửa hàng: hết hàng, nhu cầu thật, dự báo ngày mai và lượng nhập đề xuất.

Chạy từ thư mục gốc dự án (sau run_all.py):
    python app/chuan_bi_du_lieu.py      # 1 lần, tạo dữ liệu gọn cho app (~2 giây)
    streamlit run app/app.py            # hoặc bấm Run trên file này trong IDE (tự chuyển sang streamlit run)
"""
from __future__ import annotations

from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

if __name__ == "__main__" and not st.runtime.exists():
    # Bấm Run trong IDE (= python app/app.py) → tự chuyển sang "streamlit run" để mở web app trên trình duyệt
    import sys

    from streamlit.web import cli as stcli

    sys.argv = ["streamlit", "run", __file__]
    sys.exit(stcli.main())

import du_lieu as D  # noqa: E402
import giao_dien as G  # noqa: E402
from du_lieu import pt, so  # noqa: E402
from giao_dien import MAU  # noqa: E402

st.set_page_config(page_title="Hàng tươi sống – dự báo & nhập hàng", page_icon="🥬", layout="wide")
G.ap_dung()

THU = ["Thứ 2", "Thứ 3", "Thứ 4", "Thứ 5", "Thứ 6", "Thứ 7", "Chủ nhật"]
CH_MAC_DINH, SP_MAC_DINH = 122, 267  # chuỗi ví dụ mặc định
MAU_CHINH_SACH = {"a": MAU["cam"], "b": MAU["xam"], "d": MAU["ngoc"], "c": MAU["xanh"]}


def ngay_vn(d) -> str:
    d = pd.Timestamp(d)
    return f"{THU[d.dayofweek]}, {d:%d/%m}"


# ============================================================================= chọn cửa hàng / sản phẩm (giữ qua các trang)
def chon_cua_hang(trang: str) -> int:
    ch = D.cua_hang().set_index("store_id")
    ds = list(ch.index)
    info = ch.to_dict("index")  # {store_id: {cột: giá trị}} – đọc nhanh trong format_func
    cur = st.session_state.get("cua_hang", CH_MAC_DINH)
    s = st.selectbox(
        "Cửa hàng", ds, index=ds.index(cur) if cur in ds else 0, key=f"ch_{trang}",
        format_func=lambda i: f"Cửa hàng {i}  ·  thành phố {info[i]['city_id']}  ·  {info[i]['so_san_pham']} sản phẩm  ·  "
                              f"mất {pt(info[i]['ty_le_nhu_cau_mat'], 0)} nhu cầu")
    st.session_state["cua_hang"] = s
    return int(s)


def chon_san_pham(d: pd.DataFrame, trang: str) -> int:
    t = (d.groupby("product_id").agg(mat=("lost", "sum"), nc=("demand_rec", "sum"), het=("so_hours", lambda x: (x > 0).mean()))
         .sort_values("mat", ascending=False))
    c = D.chuoi().set_index("product_id").groupby(level=0).first()
    ds = list(t.index)
    cur = st.session_state.get("san_pham", SP_MAC_DINH)
    het = t["het"].astype(float).to_dict()
    ty_mat = (t["mat"] / t["nc"].where(t["nc"] > 0)).fillna(0.0).astype(float).to_dict()
    nganh = c["nganh1"].to_dict()
    p = st.selectbox(
        "Sản phẩm (xếp theo nhu cầu bị mất nhiều nhất)", ds, index=ds.index(cur) if cur in ds else 0, key=f"sp_{trang}",
        format_func=lambda i: f"Sản phẩm {i}  ·  ngành {nganh.get(i, '?')}  ·  hết hàng {pt(het[i], 0)} số ngày  ·  "
                              f"mất {pt(ty_mat[i], 0)} nhu cầu")
    st.session_state["san_pham"] = p
    return int(p)


# ============================================================================= biểu đồ dùng lại
def bar_ngang(df: pd.DataFrame, x: str, y: str, nhan: str, tieu_de_x: str, mau_col: str | None = None):
    base = alt.Chart(df).encode(
        y=alt.Y(f"{y}:N", sort=None, title=None, axis=alt.Axis(labelLimit=330, labelFontSize=12)),
        x=alt.X(f"{x}:Q", title=tieu_de_x, axis=alt.Axis(format="%", tickCount=5),
                scale=alt.Scale(domain=[0, float(df[x].max()) * 1.32], nice=False)))
    color = alt.Color(f"{mau_col}:N", scale=None, legend=None) if mau_col else alt.value(MAU["xanh"])
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(color=color, tooltip=[alt.Tooltip(f"{nhan}:N", title=" ")])
    text = base.mark_text(align="left", dx=6, fontSize=11.5, color=MAU["chu"]).encode(text=f"{nhan}:N")
    return bars + text


def bd_chinh_sach(tbl: dict[str, pd.DataFrame]):
    rows = []
    for k, t in tbl.items():
        for _, r in t.iterrows():
            v = r["Chi phí so với hiện tại"]
            rows.append({"ty_le": f"Co:Cu = {k}", "cs": r["Chính sách"], "ma": r["ma"], "v": v, "nhan": so(v, 2)})
    df = pd.DataFrame(rows)
    order = [D.CHINH_SACH[k][0] for k in ["a", "b", "d", "c"]]
    base = alt.Chart(df).encode(
        x=alt.X("ty_le:N", title=None, axis=alt.Axis(labelAngle=0, labelFontSize=12)),
        xOffset=alt.XOffset("cs:N", sort=order),
        y=alt.Y("v:Q", title="Chi phí so với cách hiện tại (= 1,00)", scale=alt.Scale(domain=[0, 1.1])))
    bars = base.mark_bar(cornerRadiusEnd=4).encode(
        color=alt.Color("cs:N", sort=order, title=None, legend=alt.Legend(labelLimit=420, columns=2, orient="top"),
                        scale=alt.Scale(domain=order, range=[MAU_CHINH_SACH[k] for k in ["a", "b", "d", "c"]])),
        tooltip=[alt.Tooltip("ty_le:N", title="Tỷ lệ"), alt.Tooltip("cs:N", title="Chính sách"), alt.Tooltip("nhan:N", title="Chi phí")])
    text = base.mark_text(dy=-7, fontSize=10.5, color=MAU["chu"]).encode(text="nhan:N")
    return bars + text


# ============================================================================= TRANG 1 – TỔNG QUAN
def trang_tong_quan():
    t = D.tong_quan_train()
    kd = D.kiem_dinh_toan_chuoi()
    kq = D.ket_qua()
    cs = kd["chi_so"].set_index("ma")
    nv = {k: v.set_index("ma") for k, v in kd["newsvendor"].items()}
    e1 = kq["e1"]["methods"]

    G.hero("Dự báo nhu cầu có xét hết hàng & tối ưu lượng nhập hàng tươi sống",
           "Khi kệ trống, doanh số ghi nhận nhỏ hơn nhu cầu thật. Hệ thống khôi phục nhu cầu bị che, dự báo ngày mai "
           "và đề xuất lượng nhập có chi phí thiếu + thừa thấp nhất.",
           [f"{so(t['so_chuoi'])} chuỗi cửa hàng × sản phẩm", f"{t['so_cua_hang']} cửa hàng · 18 thành phố",
            "4,85 triệu dòng theo ngày + 24 giờ", "FreshRetailNet-50K · CC BY 4.0"])

    a, c = cs.loc["last7_raw"], cs.loc["lgbm_rec"]
    G.hang_kpi([
        G.kpi("Ngày có hết hàng", pt(t["ty_le_ngay_het_hang"]), "ít nhất 1 giờ trong khung 6h–21h (90 ngày train)"),
        G.kpi("Nhu cầu bị mất do hết hàng", pt(t["ty_le_nhu_cau_mat"]),
              f"≈ {so(t['nhu_cau_mat'] / 1000)} nghìn đơn vị (đã chuẩn hóa)"),
        G.kpi("Sai số dự báo ngày mai (WAPE)", pt(c.WAPE), f"cách hiện tại (TB 7 ngày): {pt(a.WAPE)}",
              f"▼ {so((a.WAPE - c.WAPE) * 100, 1)} điểm", "tot"),
        G.kpi("Chi phí nhập hàng (Co:Cu = 1:4)", f"−{pt(1 - nv['1:4'].loc['c', 'Chi phí so với hiện tại'], 0)}",
              f"−{pt(1 - nv['1:2'].loc['c', 'Chi phí so với hiện tại'], 0)} ở 1:2 · "
              f"−{pt(1 - nv['1:1'].loc['c', 'Chi phí so với hiện tại'], 0)} ở 1:1",
              f"đáp ứng {pt(nv['1:4'].loc['a', 'Đáp ứng nhu cầu'])} → {pt(nv['1:4'].loc['c', 'Đáp ứng nhu cầu'])}", "tot"),
    ])
    st.write("")
    G.huy_hieu(kd["khop"], kd["run_id"], kd["n"])

    # ------------------------------------------------------------ vấn đề
    st.subheader("Vì sao khó: hết hàng dồn vào cuối ngày")
    g = D.gio_toan_chuoi().assign(nhan_het=lambda x: x.ty_le_het_hang.map(lambda v: pt(v)),
                                  nhan_ds=lambda x: x.doanh_so_tb.map(lambda v: so(v, 3)))
    c1, c2 = st.columns(2)
    with c1:
        ch = alt.Chart(g).encode(x=alt.X("gio:O", title="Giờ trong ngày", axis=alt.Axis(labelAngle=0)),
                                 y=alt.Y("ty_le_het_hang:Q", title="Tỷ lệ chuỗi đang hết hàng", axis=alt.Axis(format="%")),
                                 tooltip=[alt.Tooltip("gio:O", title="Giờ"), alt.Tooltip("nhan_het:N", title="Hết hàng")])
        G.bieu_do((ch.mark_area(color=MAU["do"], opacity=0.15) + ch.mark_line(color=MAU["do"], point=True))
                  .properties(title="Tỷ lệ hết hàng theo giờ"), 260)
    with c2:
        ch = alt.Chart(g).mark_bar(color=MAU["xanh"], cornerRadiusEnd=3).encode(
            x=alt.X("gio:O", title="Giờ trong ngày", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("doanh_so_tb:Q", title="Doanh số TB mỗi giờ"),
            tooltip=[alt.Tooltip("gio:O", title="Giờ"), alt.Tooltip("nhan_ds:N", title="Doanh số TB")])
        G.bieu_do(ch.properties(title="Doanh số trung bình theo giờ"), 260)
    g = g.set_index("gio")
    dinh = g.doanh_so_tb.loc[12:].idxmax()
    het_gio = g["ty_le_het_hang"].to_dict()
    G.ghi_chu(f"Doanh số có hai đỉnh lúc <b>{g.doanh_so_tb.loc[:12].idxmax()}h</b> và <b>{dinh}h</b>. Đến {dinh}h đã có "
              f"<b>{pt(het_gio[dinh], 0)}</b> chuỗi hết hàng, cuối ngày (21h) là "
              f"<b>{pt(het_gio[21], 0)}</b>. Phần khách đến sau khi kệ trống không để lại dấu vết trong doanh số, "
              "nên mô hình học từ doanh số sẽ dự báo thấp, cửa hàng nhập ít và lại hết hàng.")

    # ------------------------------------------------------------ giải pháp
    st.subheader("Giải pháp 3 bước")
    b1, b2, b3 = st.columns(3)
    b1.markdown(G.buoc(1, "Khôi phục nhu cầu bị che",
                       f"{pt(e1['1_khong_khoi_phuc']['tat_ca']['WAPE'])} → {pt(e1['8_ket_hop_ty_trong_va_tb_cung_thu']['tat_ca']['WAPE'])}",
                       f"Sai số khôi phục trên {so(kq['e1']['n_test_days'])} ngày giả lập che hàng. Kết hợp tỷ trọng giờ với mức "
                       "nhu cầu cùng thứ trong tuần."), unsafe_allow_html=True)
    b2.markdown(G.buoc(2, "Dự báo nhu cầu ngày mai",
                       f"WPE {pt(cs.loc['lgbm_raw', 'WPE'], 1, True)} → {pt(c.WPE, 1, True)}",
                       f"LightGBM học trên nhu cầu khôi phục: hết dự báo thấp có hệ thống, WAPE {pt(c.WAPE)}. "
                       "Cho cả khoảng P50 / P67 / P80."), unsafe_allow_html=True)
    b3.markdown(G.buoc(3, "Chọn lượng nhập (newsvendor)",
                       f"{so(nv['1:4'].loc['c', 'Chi phí so với hiện tại'], 2)}× – {so(nv['1:1'].loc['c', 'Chi phí so với hiện tại'], 2)}× chi phí",
                       "Nhập theo phân vị Cu/(Cu+Co) của phân phối nhu cầu. Chi phí so với cách nhập theo TB 7 ngày, "
                       "tùy tỷ lệ chi phí."), unsafe_allow_html=True)

    # ------------------------------------------------------------ kết quả
    st.subheader("Kết quả kiểm định")
    t1, t2, t3 = st.tabs(["① Khôi phục nhu cầu (E1)", "② Dự báo ngày mai (E2)", "③ Chi phí nhập hàng (E6)"])
    with t1:
        ten = {"1_khong_khoi_phuc": "Giữ nguyên doanh số bị che", "2_tb_ngay_du_hang_cua_chuoi": "TB các ngày đủ hàng",
               "3_tb_cung_thu_cua_chuoi": "TB cùng thứ trong tuần", "4_ty_trong_gio_theo_nganh": "Tỷ trọng giờ theo ngành",
               "5_ty_trong_gio_theo_chuoi": "Tỷ trọng giờ theo chuỗi", "6_ty_trong_gio_co_ve_nganh_k5": "Tỷ trọng giờ co về ngành (k=5)",
               "7_ty_trong_gio_co_ve_nganh_k20": "Tỷ trọng giờ co về ngành (k=20)",
               "8_ket_hop_ty_trong_va_tb_cung_thu": "Kết hợp tỷ trọng giờ + cùng thứ (đề xuất)"}
        df = pd.DataFrame([{"ten": ten[k], "wape": v["tat_ca"]["WAPE"], "mau": MAU["xanh"] if k.startswith("8") else "#c4c9d0",
                            "nhan": f"{pt(v['tat_ca']['WAPE'])}   WPE {pt(v['tat_ca']['WPE'], 1, True)}"} for k, v in e1.items()])
        G.bieu_do(bar_ngang(df.sort_values("wape"), "wape", "ten", "nhan", "WAPE khôi phục (thấp hơn là tốt hơn)", "mau"), 290)
        st.caption(f"Che doanh số của {so(kq['e1']['n_test_days'])} ngày đủ hàng từ một giờ ngẫu nhiên (theo đúng phân phối giờ "
                   "hết hàng thật), rồi so tổng nhu cầu khôi phục với tổng thật. Tham số chỉ học trên 59 ngày đầu.")
    with t2:
        df = kd["chi_so"].assign(mau=lambda x: np.where(x.ma == "lgbm_rec", MAU["xanh"], "#c4c9d0"),
                                 nhan=lambda x: [f"{pt(w)}   WPE {pt(p, 1, True)}" for w, p in zip(x.WAPE, x.WPE)])
        G.bieu_do(bar_ngang(df.sort_values("WAPE"), "WAPE", "Mô hình", "nhan", "WAPE dự báo ngày mai (thấp hơn là tốt hơn)", "mau"), 250)
        bt = kq["p4"]["bootstrap_WAPE_diff"]
        st.caption(f"Chấm trên {so(kd['n'])} dòng eval đủ hàng (26/06–02/07/2024). Khoảng tin cậy 95% của chênh lệch WAPE "
                   f"(khôi phục − thô): [{so(bt['rec - raw'][0] * 100, 2)}; {so(bt['rec - raw'][1] * 100, 2)}] điểm, "
                   "bootstrap 1.000 lần theo 898 cửa hàng.")
    with t3:
        G.bieu_do(bd_chinh_sach(kd["newsvendor"]), 300)
        st.caption("Chi phí = Cu × số đơn vị thiếu + Co × số đơn vị thừa, tính trên các ngày đủ hàng. Co:Cu = 1:4 nghĩa là "
                   "mất 1 đơn vị bán thiệt hại gấp 4 lần 1 đơn vị hàng hư.")


# ============================================================================= TRANG 2 – ĐỀ XUẤT NHẬP HÀNG
def trang_nhap_hang():
    G.dau_trang("Vận hành hằng ngày", "Đề xuất nhập hàng cho ngày mai",
                "Mỗi tối, quản lý chọn ngày cần nhập và mức chi phí; hệ thống đề xuất lượng nhập cho từng sản phẩm.")
    fc = D.du_bao()
    c1, c2, c3 = st.columns([2.2, 1.2, 1.6])
    with c1:
        s = chon_cua_hang("nhap")
    ngay_ds = sorted(fc.dt.unique())
    with c2:
        ngay = st.selectbox("Nhập hàng cho ngày", ngay_ds, format_func=ngay_vn, key="ngay_nhap")
    with c3:
        ty_le = st.segmented_control("Tỷ lệ chi phí hàng hư : mất bán (Co:Cu)", ["1:1", "1:2", "1:4", "Tùy chỉnh"],
                                     default="1:2", key="ty_le")
    ty_le = ty_le or "1:2"
    if ty_le == "Tùy chỉnh":
        k = st.slider("Mất 1 đơn vị bán thiệt hại gấp mấy lần 1 đơn vị hàng hư?", 1.0, 4.0, 3.0, 0.25)
        cu, tau = k, k / (k + 1)
    else:
        cu, tau = D.TY_LE[ty_le][0], D.TY_LE[ty_le][1]
    G.ghi_chu(f"Lượng nhập tối ưu = <b>phân vị {so(tau, 3)}</b> của phân phối nhu cầu ngày mai "
              f"(τ = Cu / (Cu + Co)). Nghĩa là nhập đủ cho khoảng <b>{pt(tau, 0)}</b> số ngày; chi phí mất bán càng cao thì "
              "càng nên nhập dư.")

    f = fc[fc.store_id == s]
    day = f[f.dt == ngay].copy()
    day["de_xuat"] = D.luong_nhap(day, "rec", ty_le, tau)
    day["hien_tai"] = day["last7_raw"]
    ch = D.chuoi().set_index("series")
    day["nganh"] = day.series.map(ch.nganh1)
    day["nhom"] = day.series.map(ch.velocity_group).map(D.TOC_DO_TEN)
    tong_dx, tong_ht = day.de_xuat.sum(), day.hien_tai.sum()
    chenh = (day.de_xuat - day.hien_tai) / day.hien_tai.replace(0, np.nan)
    G.hang_kpi([
        G.kpi("Tổng lượng nhập đề xuất", so(tong_dx, 1), f"cách hiện tại (TB 7 ngày): {so(tong_ht, 1)}",
              f"{pt(tong_dx / tong_ht - 1, 0, True)} so với cách hiện tại", "trung"),
        G.kpi("Số sản phẩm", so(len(day)), ngay_vn(ngay)),
        G.kpi("Nên nhập NHIỀU hơn ≥ 20%", so((chenh >= 0.2).sum()), "thường là hàng hay hết hàng"),
        G.kpi("Nên nhập ÍT hơn ≥ 20%", so((chenh <= -0.2).sum()), "giảm hàng thừa, hàng hư"),
    ])
    st.write("")
    bang = pd.DataFrame({
        "Sản phẩm": day.product_id.astype(str), "Ngành": day.nganh.astype(str), "Tốc độ bán": day.nhom,
        "Cách hiện tại": day.hien_tai.round(2), "Đề xuất nhập": day.de_xuat.round(2),
        "Chênh lệch": (chenh * 100).round(0),
        "Khoảng dự báo P50–P80": [f"{so(a, 2)} – {so(b, 2)}" for a, b in zip(day["lgbm_q0.500_rec"], day["lgbm_q0.800_rec"])],
        "Thực tế": [f"{so(v, 2)}" + ("  (hết hàng – bị che)" if h > 0 else "") for v, h in zip(day.sale_obs, day.so_hours)],
    }).sort_values("Đề xuất nhập", ascending=False)
    st.dataframe(bang, hide_index=True, width="stretch", height=380, column_config={
        "Cách hiện tại": st.column_config.NumberColumn(format="%.2f", help="Trung bình doanh số 7 ngày gần nhất"),
        "Đề xuất nhập": st.column_config.NumberColumn(format="%.2f",
                                                      help="Phân vị tối ưu của dự báo LightGBM học trên nhu cầu khôi phục"),
        "Chênh lệch": st.column_config.NumberColumn(format="%+.0f%%", help="Đề xuất so với cách hiện tại"),
        "Thực tế": st.column_config.TextColumn(help="Doanh số thật của ngày đó (chỉ để kiểm chứng; khi nhập hàng chưa biết)"),
    })
    st.download_button("⬇ Tải bảng đề xuất (CSV)", bang.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"de_xuat_nhap_ch{s}_{pd.Timestamp(ngay):%Y%m%d}.csv", mime="text/csv")

    # ------------------------------------------------------------ kiểm chứng
    st.divider()
    st.subheader("Nếu cửa hàng làm theo đề xuất trong 7 ngày, kết quả ra sao?")
    pham_vi = st.segmented_control("Phạm vi", ["Cửa hàng này", "Toàn chuỗi"], default="Toàn chuỗi", key="pv")
    if pham_vi == "Cửa hàng này":
        tbl = D.mo_phong(f, ty_le if ty_le in D.TY_LE else None, cu, tau)
        n = int((f.so_hours == 0).sum())
    elif ty_le in D.TY_LE:
        kd = D.kiem_dinh_toan_chuoi()
        tbl, n = kd["newsvendor"][ty_le], kd["n"]
    else:
        tbl, n = D.mo_phong(fc, None, cu, tau), int((fc.so_hours == 0).sum())
    t = tbl.set_index("ma").to_dict("index")  # {mã chính sách: {chỉ số: giá trị}}
    G.hang_kpi([
        G.kpi("Chi phí thiếu + thừa", so(t["c"]["Chi phí so với hiện tại"], 2) + "×", "so với nhập theo TB 7 ngày (= 1,00)",
              f"{pt(t['c']['Chi phí so với hiện tại'] - 1, 0, True)} chi phí",
              "tot" if t["c"]["Chi phí so với hiện tại"] < 1 else "xau"),
        G.kpi("Tỷ lệ đáp ứng nhu cầu", pt(t["c"]["Đáp ứng nhu cầu"]), f"cách hiện tại: {pt(t['a']['Đáp ứng nhu cầu'])}",
              f"{'+' if t['c']['Đáp ứng nhu cầu'] >= t['a']['Đáp ứng nhu cầu'] else '−'}"
              f"{so(abs(t['c']['Đáp ứng nhu cầu'] - t['a']['Đáp ứng nhu cầu']) * 100, 1)} điểm",
              "tot" if t["c"]["Đáp ứng nhu cầu"] >= t["a"]["Đáp ứng nhu cầu"] else "xau"),
        G.kpi("Tỷ lệ hàng thừa", pt(t["c"]["Hàng thừa"]), f"cách hiện tại: {pt(t['a']['Hàng thừa'])}"),
        G.kpi("So với newsvendor trên doanh số thô", so(t["c"]["Chi phí"] / t["b"]["Chi phí"], 3) + "×",
              "lợi ích riêng của bước khôi phục nhu cầu"),
    ])
    st.write("")
    if pham_vi == "Toàn chuỗi" and ty_le in D.TY_LE:
        kd = D.kiem_dinh_toan_chuoi()  # đã cache – gọi lại để biến luôn được gán ở nhánh này
        G.huy_hieu(kd["khop"], kd["run_id"], n)
    elif pham_vi == "Cửa hàng này":
        G.ghi_chu(f"Chỉ {so(n)} dòng đủ hàng của cửa hàng này trong 7 ngày: kết quả dao động nhiều, chỉ mang tính minh họa. "
                  "Xem phạm vi toàn chuỗi để có kết luận chắc chắn.", "warn")
    st.dataframe(pd.DataFrame({"Chính sách": tbl["Chính sách"],
                               "Chi phí so với hiện tại": tbl["Chi phí so với hiện tại"].map(lambda v: so(v, 3)),
                               "Đáp ứng nhu cầu": tbl["Đáp ứng nhu cầu"].map(pt), "Hàng thừa": tbl["Hàng thừa"].map(pt)}),
                 hide_index=True, width="stretch")
    st.caption(f"Tính trên {so(n)} dòng eval đủ hàng – nơi nhu cầu thật quan sát được trọn vẹn. "
               "Không dùng ngày hết hàng để chấm vì khi đó doanh số nhỏ hơn nhu cầu thật.")


# ============================================================================= TRANG 3 – CỬA HÀNG
def trang_cua_hang():
    G.dau_trang("Phân tích", "Hết hàng tại cửa hàng", "Cửa hàng hết hàng lúc nào, sản phẩm nào mất nhiều nhu cầu nhất.")
    s = chon_cua_hang("ch")
    d = D.ngay_cua_hang(s)
    chs = D.cua_hang()
    t = D.tong_quan_train()
    r = chs.set_index("store_id").loc[s].to_dict()  # {cột: giá trị} của cửa hàng đang chọn
    hang = int((chs.ty_le_nhu_cau_mat > r['ty_le_nhu_cau_mat']).sum()) + 1
    d1 = r['ty_le_ngay_het_hang'] - t["ty_le_ngay_het_hang"]
    d2 = r['ty_le_nhu_cau_mat'] - t["ty_le_nhu_cau_mat"]
    G.hang_kpi([
        G.kpi("Số sản phẩm", so(r['so_san_pham']), f"thành phố {int(r['city_id'])}"),
        G.kpi("Ngày có hết hàng", pt(r['ty_le_ngay_het_hang']), f"toàn chuỗi: {pt(t['ty_le_ngay_het_hang'])}",
              f"{'▲' if d1 > 0 else '▼'} {so(abs(d1) * 100, 1)} điểm so với toàn chuỗi", "xau" if d1 > 0 else "tot"),
        G.kpi("Nhu cầu bị mất", pt(r['ty_le_nhu_cau_mat']), f"≈ {so(r['nhu_cau_mat'], 0)} đơn vị / 90 ngày",
              f"{'▲' if d2 > 0 else '▼'} {so(abs(d2) * 100, 1)} điểm so với toàn chuỗi", "xau" if d2 > 0 else "tot"),
        G.kpi("Xếp hạng mất nhu cầu", f"#{hang}", "trên 898 cửa hàng (1 = mất nhiều nhất)"),
    ])
    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        g = pd.concat([D.gio_cua_hang().query("store_id == @s").assign(nguon=f"Cửa hàng {s}"),
                       D.gio_toan_chuoi().assign(nguon="Toàn chuỗi")])
        g["nhan"] = g.ty_le_het_hang.map(pt)
        ch = alt.Chart(g).mark_line(point=True).encode(
            x=alt.X("gio:O", title="Giờ", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("ty_le_het_hang:Q", title="Tỷ lệ hết hàng", axis=alt.Axis(format="%")),
            color=alt.Color("nguon:N", title=None, scale=alt.Scale(domain=[f"Cửa hàng {s}", "Toàn chuỗi"],
                                                                   range=[MAU["do"], MAU["xam"]])),
            strokeDash=alt.StrokeDash("nguon:N", legend=None, scale=alt.Scale(domain=[f"Cửa hàng {s}", "Toàn chuỗi"],
                                                                              range=[[1, 0], [4, 3]])),
            tooltip=[alt.Tooltip("nguon:N", title=" "), alt.Tooltip("gio:O", title="Giờ"), alt.Tooltip("nhan:N", title="Hết hàng")])
        G.bieu_do(ch.properties(title="Tỷ lệ hết hàng theo giờ"), 280)
    with c2:
        n = d.groupby("dt")[["sale_obs", "demand_rec"]].sum().reset_index()
        n["mat"] = (n.demand_rec - n.sale_obs).map(lambda v: so(v, 1))
        base = alt.Chart(n).encode(x=alt.X("dt:T", title=None, axis=alt.Axis(format="%d/%m")))
        band = base.mark_area(color=MAU["do"], opacity=0.18).encode(y=alt.Y("sale_obs:Q", title="Đơn vị / ngày"), y2="demand_rec:Q")
        lines = alt.Chart(n.melt("dt", ["sale_obs", "demand_rec"]).replace(
            {"sale_obs": "Doanh số quan sát", "demand_rec": "Nhu cầu khôi phục"})).mark_line().encode(
            x="dt:T", y="value:Q",
            color=alt.Color("variable:N", title=None, scale=alt.Scale(domain=["Nhu cầu khôi phục", "Doanh số quan sát"],
                                                                      range=[MAU["xanh"], MAU["xam"]])))
        hover = base.mark_rule(opacity=0).encode(tooltip=[alt.Tooltip("dt:T", title="Ngày", format="%d/%m"),
                                                          alt.Tooltip("mat:N", title="Nhu cầu bị mất")])
        G.bieu_do((band + lines + hover).properties(title="Cả cửa hàng theo ngày – vùng đỏ là nhu cầu bị mất"), 280)

    st.subheader("Bản đồ hết hàng: 20 sản phẩm mất nhiều nhu cầu nhất")
    top = d.groupby("product_id").lost.sum().nlargest(20).index
    h = d[d.product_id.isin(top)].assign(sp=lambda x: "SP " + x.product_id.astype(str))
    thu_tu = ["SP " + str(i) for i in top]
    ch = alt.Chart(h).mark_rect(cornerRadius=1.5, stroke="#ffffff", strokeWidth=0.6).encode(
        x=alt.X("yearmonthdate(dt):O", title=None, axis=alt.Axis(format="%d/%m", labelAngle=0, labelOverlap=True)),
        y=alt.Y("sp:N", sort=thu_tu, title=None),
        color=alt.Color("so_hours:Q", title="Số giờ hết hàng (6h–21h)",
                        scale=alt.Scale(scheme="orangered", domain=[0, 16]), legend=alt.Legend(orient="top", gradientLength=220)),
        tooltip=[alt.Tooltip("sp:N", title="Sản phẩm"), alt.Tooltip("dt:T", title="Ngày", format="%d/%m"),
                 alt.Tooltip("so_hours:Q", title="Giờ hết hàng"), alt.Tooltip("sale_obs:Q", title="Doanh số", format=".2f"),
                 alt.Tooltip("demand_rec:Q", title="Nhu cầu khôi phục", format=".2f")])
    G.bieu_do(ch, 420)

    st.subheader("Xếp hạng sản phẩm")
    c = D.chuoi().query("store_id == @s").set_index("product_id")
    b = d.groupby("product_id").agg(nc=("demand_rec", "sum"), mat=("lost", "sum"), het=("so_hours", lambda x: (x > 0).mean()))
    b = b.join(c[["nganh1", "velocity_group", "sb_class"]]).sort_values("mat", ascending=False).reset_index()
    st.dataframe(pd.DataFrame({
        "Sản phẩm": b.product_id.astype(str), "Ngành": b.nganh1.astype(str), "Tốc độ bán": b.velocity_group.map(D.TOC_DO_TEN),
        "Mẫu nhu cầu": b.sb_class.map(D.SB_TEN), "Ngày hết hàng": b.het * 100, "Nhu cầu bị mất (%)": (b.mat / b.nc).fillna(0) * 100,
        "Nhu cầu bị mất (đv)": b.mat, "Nhu cầu 90 ngày": b.nc}),
        hide_index=True, width="stretch", height=360, column_config={
            "Nhu cầu bị mất (đv)": st.column_config.NumberColumn(format="%.1f"),
            "Nhu cầu 90 ngày": st.column_config.NumberColumn(format="%.1f"),
            "Ngày hết hàng": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100),
            "Nhu cầu bị mất (%)": st.column_config.ProgressColumn(format="%.0f%%", min_value=0, max_value=100)})


# ============================================================================= TRANG 4 – SẢN PHẨM
def trang_san_pham():
    G.dau_trang("Phân tích", "Chi tiết một sản phẩm",
                "Doanh số quan sát so với nhu cầu khôi phục, từng giờ trong ngày, và dự báo ngày mai kèm khoảng tin cậy.")
    c1, c2 = st.columns(2)
    with c1:
        s = chon_cua_hang("sp")
    d = D.ngay_cua_hang(s)
    with c2:
        p = chon_san_pham(d, "sp")
    x = d[d.product_id == p].sort_values("dt")
    info = D.chuoi().query("store_id == @s and product_id == @p").iloc[0]
    G.hang_kpi([
        G.kpi("Ngày có hết hàng", pt((x.so_hours > 0).mean(), 0), f"{int((x.so_hours > 0).sum())} / {len(x)} ngày"),
        G.kpi("Nhu cầu bị mất", pt(x.lost.sum() / x.demand_rec.sum() if x.demand_rec.sum() else 0, 0),
              f"≈ {so(x.lost.sum(), 1)} đơn vị / 90 ngày"),
        G.kpi("Bình quân mỗi ngày", f"{so(x.sale_obs.mean(), 2)} → {so(x.demand_rec.mean(), 2)}", "doanh số quan sát → nhu cầu khôi phục"),
        G.kpi("Phân loại", D.TOC_DO_TEN[int(info.velocity_group)], f"mẫu nhu cầu: {D.SB_TEN[info.sb_class]} · ngành {info.nganh1}"),
    ])
    st.write("")

    # ---- 90 ngày
    m = x.melt("dt", ["sale_obs", "demand_rec"]).replace({"sale_obs": "Doanh số quan sát", "demand_rec": "Nhu cầu khôi phục"})
    lines = alt.Chart(m).mark_line().encode(
        x=alt.X("dt:T", title=None, axis=alt.Axis(format="%d/%m")), y=alt.Y("value:Q", title="Đơn vị / ngày"),
        color=alt.Color("variable:N", title=None, scale=alt.Scale(domain=["Nhu cầu khôi phục", "Doanh số quan sát", "Ngày hết hàng"],
                                                                  range=[MAU["xanh"], MAU["xam"], MAU["do"]])))
    pts = alt.Chart(x[x.so_hours > 0].assign(nhan="Ngày hết hàng")).mark_point(filled=True, opacity=0.85).encode(
        x="dt:T", y="sale_obs:Q", size=alt.Size("so_hours:Q", legend=None, scale=alt.Scale(range=[20, 140])),
        color=alt.Color("nhan:N", scale=alt.Scale(domain=["Nhu cầu khôi phục", "Doanh số quan sát", "Ngày hết hàng"],
                                                  range=[MAU["xanh"], MAU["xam"], MAU["do"]]), title=None),
        tooltip=[alt.Tooltip("dt:T", title="Ngày", format="%d/%m"), alt.Tooltip("so_hours:Q", title="Giờ hết hàng"),
                 alt.Tooltip("sale_obs:Q", title="Doanh số", format=".2f"), alt.Tooltip("demand_rec:Q", title="Nhu cầu khôi phục", format=".2f")])
    G.bieu_do((lines + pts).properties(title="90 ngày train – chấm đỏ là ngày hết hàng (to hơn = hết hàng nhiều giờ hơn)"), 300)

    # ---- một ngày theo giờ
    c1, c2 = st.columns([2, 1])
    ngay_het = x[x.so_hours > 0]
    mac_dinh = (ngay_het.loc[ngay_het.lost.idxmax(), "dt"] if len(ngay_het) else x.dt.iloc[-1])
    with c2:
        st.markdown("##### Xem từng giờ của một ngày")
        ng = st.select_slider("Ngày", options=list(x.dt), value=mac_dinh, format_func=lambda v: f"{v:%d/%m}", key=f"ng_{s}_{p}")
        r = x[x.dt == ng].iloc[0]
        gio = D.gio_mot_ngay(int(r.series), f"{ng:%Y-%m-%d}")
        het_tu = int(gio[gio.het_hang].gio.min()) if gio is not None and gio.het_hang.any() else None
        st.markdown(G.kpi("Doanh số quan sát → nhu cầu khôi phục", f"{so(r.sale_obs, 2)} → {so(r.demand_rec, 2)}",
                          (f"hết hàng {int(r.so_hours)} giờ, bắt đầu từ {het_tu}h" if het_tu is not None else "đủ hàng cả ngày"),
                          (f"+{pt(r.demand_rec / r.sale_obs - 1, 0)} nhu cầu bị che" if r.sale_obs > 0 and r.lost > 0 else ""),
                          "xau"), unsafe_allow_html=True)
    with c1:
        if gio is None:
            st.info("Không đọc được dữ liệu theo giờ. Chạy python app/chuan_bi_du_lieu.py để tạo results/app/gio_ngay.parquet "
                    "(hoặc đóng chương trình đang ghi kho DuckDB) rồi tải lại trang.")
        else:
            gio["trang_thai"] = np.where(gio.het_hang, "Hết hàng", "Còn hàng")
            gio["tran"] = max(float(gio.doanh_so.max()), 0.1) * 1.08
            ch = alt.Chart(gio).mark_bar(cornerRadiusEnd=3).encode(
                x=alt.X("gio:O", title="Giờ", axis=alt.Axis(labelAngle=0)), y=alt.Y("doanh_so:Q", title="Doanh số"),
                color=alt.Color("trang_thai:N", title=None, scale=alt.Scale(domain=["Còn hàng", "Hết hàng"], range=[MAU["xanh"], MAU["do"]])),
                tooltip=[alt.Tooltip("gio:O", title="Giờ"), alt.Tooltip("doanh_so:Q", title="Doanh số", format=".2f"),
                         alt.Tooltip("trang_thai:N", title="Trạng thái")])
            nen = alt.Chart(gio[gio.het_hang]).mark_bar(color=MAU["do"], opacity=0.10, width={"band": 1},
                                                        cornerRadiusEnd=0).encode(x="gio:O", y="tran:Q")
            G.bieu_do((nen + ch).properties(title=f"{ngay_vn(ng)} – doanh số từng giờ, nền đỏ là giờ kệ trống"), 260)

    # ---- dự báo 7 ngày
    st.subheader("Dự báo ngày mai trong 7 ngày đánh giá")
    f = D.du_bao().query("store_id == @s and product_id == @p").sort_values("dt").copy()
    if f.empty:
        st.info("Không có dự báo cho sản phẩm này.")
        return
    f["trang_thai"] = np.where(f.so_hours > 0, "Thực tế (hết hàng – bị che)", "Thực tế (đủ hàng)")
    band = alt.Chart(f).mark_area(color=MAU["xanh"], opacity=0.16).encode(
        x=alt.X("dt:T", title=None, axis=alt.Axis(format="%d/%m", tickCount=7)),
        y=alt.Y("lgbm_q0\\.500_rec:Q", title="Đơn vị", scale=alt.Scale(zero=False)), y2="lgbm_q0\\.800_rec:Q")
    m = f.melt("dt", ["lgbm_rec", "lgbm_raw", "last7_raw"]).replace(
        {"lgbm_rec": "Dự báo – khôi phục (đề xuất)", "lgbm_raw": "Dự báo – doanh số thô", "last7_raw": "TB 7 ngày (hiện tại)"})
    dom = ["Dự báo – khôi phục (đề xuất)", "Dự báo – doanh số thô", "TB 7 ngày (hiện tại)"]
    lines = alt.Chart(m).mark_line(point=True).encode(
        x="dt:T", y="value:Q",
        color=alt.Color("variable:N", title=None, scale=alt.Scale(domain=dom, range=[MAU["xanh"], MAU["xam"], MAU["cam"]])),
        strokeDash=alt.StrokeDash("variable:N", legend=None, scale=alt.Scale(domain=dom, range=[[1, 0], [5, 3], [2, 2]])),
        tooltip=[alt.Tooltip("variable:N", title=" "), alt.Tooltip("dt:T", title="Ngày", format="%d/%m"),
                 alt.Tooltip("value:Q", title="Giá trị", format=".2f")])
    thuc = alt.Chart(f).mark_point(size=110, strokeWidth=2.2).encode(
        x="dt:T", y="sale_obs:Q",
        shape=alt.Shape("trang_thai:N", title=None, scale=alt.Scale(domain=["Thực tế (đủ hàng)", "Thực tế (hết hàng – bị che)"],
                                                                     range=["circle", "triangle-down"])),
        fill=alt.Fill("trang_thai:N", legend=None, scale=alt.Scale(domain=["Thực tế (đủ hàng)", "Thực tế (hết hàng – bị che)"],
                                                                   range=[MAU["chu"], "#ffffff"])),
        color=alt.value(MAU["chu"]),
        tooltip=[alt.Tooltip("dt:T", title="Ngày", format="%d/%m"), alt.Tooltip("sale_obs:Q", title="Thực tế", format=".2f"),
                 alt.Tooltip("so_hours:Q", title="Giờ hết hàng")])
    G.bieu_do((band + lines + thuc).resolve_scale(color="independent", shape="independent")
              .properties(title="Dải xanh nhạt = khoảng dự báo P50–P80; tam giác rỗng = ngày hết hàng (doanh số nhỏ hơn nhu cầu)"), 320)
    n = int((f.so_hours == 0).sum())
    if n:
        cs = D.bang_chi_so(f, ("last7_raw", "lgbm_raw", "lgbm_rec"))
        st.dataframe(pd.DataFrame({"Mô hình": cs["Mô hình"], "WAPE": cs.WAPE.map(pt),
                                   "WPE": cs.WPE.map(lambda v: pt(v, 1, True))}), hide_index=True, width="stretch")
    st.caption(f"Sai số tính trên {n} ngày đủ hàng của riêng sản phẩm này – quá ít để kết luận; xem trang "
               "“Chỉ số & kiểm định” cho kết quả trên toàn bộ 206.562 dòng.")


# ============================================================================= TRANG 5 – CHỈ SỐ & KIỂM ĐỊNH
def trang_chi_so():
    G.dau_trang("Phương pháp", "Chỉ số đánh giá và kiểm định", "Vì sao dùng WAPE + WPE, không dùng MAPE – kiểm chứng trên dữ liệu thật.")
    kd = D.kiem_dinh_toan_chuoi()
    kq = D.ket_qua()["p4"]
    t1, t2, t3, t4, t5 = st.tabs(["Định nghĩa", "Tự tính thử", "Vì sao không dùng MAPE", "Theo nhóm hàng", "Độ tin cậy"])
    with t1:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**WAPE** – độ lớn sai số")
            st.latex(r"\mathrm{WAPE}=\frac{\sum_i|\hat y_i-y_i|}{\sum_i y_i}")
            st.markdown("Cứ 100 đơn vị bán ra, dự báo lệch tổng cộng bao nhiêu đơn vị. Là MAPE **có trọng số theo lượng bán**: "
                        "sai trên hàng bán chạy được tính nặng hơn.")
        with c2:
            st.markdown("**WPE** – chiều lệch")
            st.latex(r"\mathrm{WPE}=\frac{\sum_i(\hat y_i-y_i)}{\sum_i y_i}")
            st.markdown("**Âm** = dự báo thấp → nhập thiếu → hết hàng. **Dương** = dự báo cao → hàng thừa. "
                        "Luôn đọc cùng WAPE vì lệch thiếu và thừa có thể triệt tiêu nhau.")
        with c3:
            st.markdown("**MAPE** – không dùng")
            st.latex(r"\mathrm{MAPE}=\frac{1}{n}\sum_i\frac{|\hat y_i-y_i|}{y_i}")
            st.markdown("Không xác định khi doanh số = 0, bùng nổ ở hàng bán ít và **thiên vị dự báo thấp** (Tofallis, 2015).")
        G.ghi_chu("Một dòng = một sản phẩm × một cửa hàng × một ngày. Chỉ chấm trên các dòng <b>đủ hàng</b>, vì khi hết hàng "
                  "doanh số không phải nhu cầu thật. Bài báo gốc FreshRetailNet-50K dùng đúng hai chỉ số và cách chấm này.")
    with t2:
        st.markdown("Sửa số trong bảng (ví dụ đổi thực tế ngày 28/06 từ 0,40 thành 0,05) để thấy MAPE nhảy vọt còn WAPE gần như không đổi.")
        v = D.du_bao().query("series == 6").sort_values("dt")
        df = pd.DataFrame({"Ngày": v.dt.dt.strftime("%d/%m"), "Thực tế": v.sale_obs.round(2).astype(float),
                           "Dự báo": v.lgbm_rec.round(2).astype(float)})
        ed = st.data_editor(df, hide_index=True, width="stretch", disabled=["Ngày"], key="vd")
        y, p = ed["Thực tế"].to_numpy(float), ed["Dự báo"].to_numpy(float)
        G.hang_kpi([G.kpi("WAPE", pt(D.wape(p, y)), f"Σ|lệch| = {so(np.abs(p - y).sum(), 2)} / Σ thực tế = {so(y.sum(), 2)}"),
                    G.kpi("WPE", pt(D.wpe(p, y), 1, True), "dương = dự báo dư"),
                    G.kpi("MAPE", pt(D.mape(p, y)), "trung bình % sai từng ngày")])
        st.caption("Dữ liệu thật: cửa hàng 0, chuỗi số 6, 7 ngày eval đều đủ hàng; dự báo LightGBM học trên nhu cầu khôi phục.")
    with t3:
        cs = kd["chi_so"].copy()
        cs["Hạng theo WAPE"] = cs.WAPE.rank().astype(int)
        cs["Hạng theo MAPE"] = cs.MAPE.rank().astype(int)
        hien = cs.sort_values("WAPE")
        st.dataframe(pd.DataFrame({"Mô hình": hien["Mô hình"], "WAPE": hien.WAPE.map(pt),
                                   "WPE": hien.WPE.map(lambda v: pt(v, 1, True)), "MAPE": hien.MAPE.map(pt),
                                   "Hạng theo WAPE": hien["Hạng theo WAPE"], "Hạng theo MAPE": hien["Hạng theo MAPE"]}),
                     hide_index=True, width="stretch")
        cc = cs.set_index("ma")
        G.ghi_chu(f"Theo MAPE, mô hình học từ <b>doanh số bị che</b> (dự báo thấp {pt(-cc.at['lgbm_raw', 'WPE'])}) lại xếp trên "
                  f"mô hình khôi phục ({pt(cc.at['lgbm_raw', 'MAPE'])} so với {pt(cc.at['lgbm_rec', 'MAPE'])}). MAPE thưởng cho "
                  "đúng lỗi mà đề tài muốn sửa, nên đội dùng WAPE + WPE.", "warn")
        d = D.du_bao().query("so_hours == 0")
        y = d.sale_obs.to_numpy(np.float64)
        ape = np.abs(d.lgbm_rec.to_numpy(np.float64) - y)[y > 0] / y[y > 0]
        nho = y[y > 0] < 0.2
        st.caption(f"Dòng có doanh số < 0,2 chiếm {pt(nho.mean())} số dòng và {pt(y[y > 0][nho].sum() / y.sum())} tổng nhu cầu, "
                   f"nhưng gây ra {pt(ape[nho].sum() / ape.sum())} tổng sai số của MAPE. {pt((y == 0).mean())} dòng đủ hàng có "
                   "doanh số = 0 (MAPE không xác định).")
    with t4:
        d = D.du_bao().query("so_hours == 0").merge(D.chuoi()[["series", "velocity_group", "sb_class"]], on="series")
        rows = []
        nhom_cot: list[tuple[str, dict[Any, str]]] = [("velocity_group", D.TOC_DO_TEN), ("sb_class", D.SB_TEN)]
        for col, ten_nhom in nhom_cot:
            for g, x in d.groupby(col):
                y = x.sale_obs.to_numpy(np.float64)
                for m, ten in [("lgbm_raw", "Học trên doanh số thô"), ("lgbm_rec", "Học trên nhu cầu khôi phục")]:
                    rows.append({"loai": "Theo tốc độ bán" if col == "velocity_group" else "Theo mẫu nhu cầu",
                                 "nhom": ten_nhom[g], "mh": ten, "wape": D.wape(x[m].to_numpy(np.float64), y),
                                 "n": len(x)})
        df = pd.DataFrame(rows)
        df["nhan"] = df.wape.map(lambda v: pt(v))
        for loai, thu_tu in [("Theo tốc độ bán", list(D.TOC_DO_TEN.values())), ("Theo mẫu nhu cầu", list(D.SB_TEN.values()))]:
            x = df[df.loai == loai]
            base = alt.Chart(x).encode(x=alt.X("nhom:N", sort=thu_tu, title=None, axis=alt.Axis(labelAngle=0)),
                                       xOffset=alt.XOffset("mh:N"), y=alt.Y("wape:Q", title="WAPE", axis=alt.Axis(format="%")))
            ch = base.mark_bar(cornerRadiusEnd=3).encode(
                color=alt.Color("mh:N", title=None, scale=alt.Scale(domain=["Học trên doanh số thô", "Học trên nhu cầu khôi phục"],
                                                                    range=[MAU["xam"], MAU["xanh"]])),
                tooltip=[alt.Tooltip("nhom:N", title="Nhóm"), alt.Tooltip("mh:N", title=" "), alt.Tooltip("nhan:N", title="WAPE"),
                         alt.Tooltip("n:Q", title="Số dòng", format=",")])
            G.bieu_do((ch + base.mark_text(dy=-7, fontSize=10).encode(text="nhan:N")).properties(title=loai), 260)
        G.ghi_chu("Khôi phục có lợi ở nơi hết hàng thật sự che nhu cầu (hàng bán nhanh, gián đoạn, cục bộ) và bất lợi ở hàng bán "
                  "chậm, thất thường. Đây là lời giải thích cho việc các nghiên cứu trước kết luận trái ngược nhau.")
    with t5:
        bt = kq["bootstrap_WAPE_diff"]
        ten = {"rec - raw": "Khôi phục − doanh số thô", "rec - last7": "Khôi phục − TB 7 ngày", "rec - l1": "Khôi phục − mức 1"}
        st.markdown("**Khoảng tin cậy 95% của chênh lệch WAPE** (bootstrap 1.000 lần theo 898 cửa hàng)")
        st.dataframe(pd.DataFrame([{"So sánh": ten[k], "Cận dưới (điểm %)": so(v[0] * 100, 2), "Cận trên (điểm %)": so(v[1] * 100, 2),
                                    "Kết luận": "Khác biệt có ý nghĩa (không chứa 0)" if v[1] < 0 else "Chưa chắc chắn"}
                                   for k, v in bt.items()]), hide_index=True, width="stretch")
        d = D.du_bao().query("so_hours == 0")
        rows = [{"q": a, "nguon": ten_, "phu": float((d.sale_obs <= d[f"lgbm_q{a:.3f}_{k}"]).mean())}
                for a in (0.5, 0.667, 0.8) for k, ten_ in [("raw", "Doanh số thô"), ("rec", "Nhu cầu khôi phục"), ("l1", "Mức 1")]]
        df = pd.DataFrame(rows).assign(nhan=lambda x: x.phu.map(pt), qn=lambda x: x.q.map(lambda a: f"P{round(a * 100)}"))
        base = alt.Chart(df).encode(x=alt.X("qn:N", title="Phân vị dự báo", axis=alt.Axis(labelAngle=0)),
                                    xOffset=alt.XOffset("nguon:N", sort=["Doanh số thô", "Nhu cầu khôi phục", "Mức 1"]),
                                    y=alt.Y("phu:Q", title="Tỷ lệ ngày thực tế ≤ dự báo", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])))
        ch = base.mark_bar(cornerRadiusEnd=3).encode(color=alt.Color("nguon:N", title=None, sort=["Doanh số thô", "Nhu cầu khôi phục", "Mức 1"],
                                                                     scale=alt.Scale(range=[MAU["xam"], MAU["xanh"], MAU["ngoc"]])))
        muc = alt.Chart(pd.DataFrame({"qn": ["P50", "P67", "P80"], "v": [0.5, 0.667, 0.8]})).mark_tick(
            color=MAU["chu"], thickness=2.5, size=200).encode(x="qn:N", y="v:Q")
        G.bieu_do((ch + base.mark_text(dy=-7, fontSize=10).encode(text="nhan:N") + muc)
                  .properties(title="Độ phủ thực tế của khoảng dự báo (vạch đen = mục tiêu)"), 300)
        st.caption("Học trên doanh số thô, P80 chỉ phủ khoảng 76% số ngày: nhập theo P80 sẽ hết hàng nhiều hơn mức quản lý tưởng.")


# ============================================================================= TRANG 6 – DỮ LIỆU
def trang_du_lieu():
    G.dau_trang("Phương pháp", "Bộ dữ liệu và chất lượng", "FreshRetailNet-50K (Wang et al., 2025) – Dingdong, giấy phép CC BY 4.0.")
    t = D.tong_quan_train()
    G.hang_kpi([G.kpi("Số dòng", "4.850.000", "train 4,5 triệu + eval 350 nghìn"),
                G.kpi("Chuỗi cửa hàng × sản phẩm", so(t["so_chuoi"]), "898 cửa hàng × 865 sản phẩm"),
                G.kpi("Thời gian", "97 ngày", "28/03 – 02/07/2024"),
                G.kpi("Độ chi tiết", "24 giờ", "doanh số + trạng thái hết hàng mỗi giờ")])
    st.write("")
    c1, c2 = st.columns([1.1, 1])
    with c1:
        st.subheader("Các cột chính")
        st.dataframe(pd.DataFrame([
            ("store_id, product_id", "Cửa hàng, sản phẩm – một cặp là một chuỗi"),
            ("first/second/third_category_id", "Ngành hàng 3 cấp"),
            ("sale_amount", "Doanh số ngày (đã chuẩn hóa)"),
            ("hours_sale", "24 số: doanh số từng giờ"),
            ("hours_stock_status", "24 số 0/1: 1 = hết hàng giờ đó"),
            ("stock_hour6_22_cnt", "Số giờ hết hàng – thực chất đếm giờ 6..21"),
            ("discount", "Tỷ lệ giá bán / giá gốc (1 = không giảm)"),
            ("holiday_flag, activity_flag", "Cờ ngày lễ (gồm cả cuối tuần), khuyến mãi"),
            ("precpt, avg_temperature, …", "Mưa, nhiệt độ, độ ẩm, gió"),
        ], columns=["Cột", "Ý nghĩa"]), hide_index=True, width="stretch", height=360)
    with c2:
        st.subheader("Ba điều cần biết")
        G.ghi_chu("<b>Giờ 6..21:</b> cột đếm giờ hết hàng khớp 100% với khung 6h–21h; tính cả giờ 22 chỉ khớp 58%.")
        G.ghi_chu("<b>Cờ lễ gồm cuối tuần:</b> holiday_flag = 1 cho 100% thứ 7 → tách thành is_weekend và is_holiday.")
        G.ghi_chu("<b>Dịch chuyển phân phối:</b> tập eval nóng hơn train (22°C → 29°C), doanh số cao hơn ~19% – phép thử khó và thực tế.")
    st.subheader("20 kiểm tra chất lượng dữ liệu (lớp Silver)")
    q = D.dq()
    st.dataframe(pd.DataFrame({"#": q.stt, "Kiểm tra": q.kiem_tra, "Kết quả": q.ket_qua.map(lambda v: so(v, 1 if v % 1 else 0)),
                               "Xử lý": q.xu_ly}), hide_index=True, width="stretch", height=420)


# ============================================================================= ĐIỀU HƯỚNG
if not D.co_du_lieu():
    st.error("Chưa có dữ liệu cho app. Chạy lần lượt:\n\n`python run_all.py`\n\n`python app/chuan_bi_du_lieu.py`")
    st.stop()

pg = st.navigation({
    "": [st.Page(trang_tong_quan, title="Tổng quan", icon=":material/space_dashboard:", default=True, url_path="tong-quan")],
    "Vận hành": [st.Page(trang_nhap_hang, title="Đề xuất nhập hàng", icon=":material/shopping_cart:", url_path="nhap-hang"),
                 st.Page(trang_cua_hang, title="Cửa hàng", icon=":material/storefront:", url_path="cua-hang"),
                 st.Page(trang_san_pham, title="Sản phẩm", icon=":material/inventory_2:", url_path="san-pham")],
    "Phương pháp": [st.Page(trang_chi_so, title="Chỉ số & kiểm định", icon=":material/insights:", url_path="chi-so"),
                    st.Page(trang_du_lieu, title="Dữ liệu", icon=":material/database:", url_path="du-lieu")],
})
with st.sidebar:
    st.divider()
    st.caption("Dữ liệu: FreshRetailNet-50K (Wang et al., 2025), CC BY 4.0. Doanh số đã được chuẩn hóa nên chi phí là tương đối.")
pg.run()
