"""Tạo bộ hình cho báo cáo từ kết quả trên TOÀN BỘ dữ liệu.

Đọc: kho DuckDB (warehouse/freshretail.duckdb, chỉ đọc), results/e1_compare_full_seed2026.json,
     results/p4_ket_qua_full.json
Ghi: results/figures/bao_cao/h1..h8_*.png (200 dpi, nền trắng, dùng cho PDF)

Quy ước màu (giữ thống nhất mọi hình):
    xanh dương #257de0  phương pháp của đội (khôi phục kết hợp)
    xám        #9c9c9c  các mốc so sánh (dữ liệu thô, cách hiện tại)
    cam        #f47230  dữ liệu mức 1 (không biết hết hàng)

Chạy (sau run_all.py):
    python scripts/ve_hinh_bao_cao.py
"""
import io as _io
import json
import sys
from pathlib import Path

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):
        _s.reconfigure(encoding="utf-8", errors="replace")

import duckdb  # noqa: E402
import matplotlib  # noqa: E402
import matplotlib.dates  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "bao_cao"
OUT.mkdir(parents=True, exist_ok=True)
DB = ROOT / "warehouse" / "freshretail.duckdb"

BLUE, GRAY, ORANGE, RED = "#257de0", "#9c9c9c", "#f47230", "#dc3c3d"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "Arial", "font.size": 10, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.titlecolor": TEXT, "axes.axisbelow": True, "legend.frameon": False, "figure.dpi": 100,
})


def so(n):
    """Số nguyên kiểu Việt Nam: 888.756"""
    return f"{n:,}".replace(",", ".")


def pct(v, sign=False):
    if abs(v) < 0.0005:
        v = 0.0
    s = f"{v * 100:+.1f}%" if sign else f"{v * 100:.1f}%"
    return s.replace(".", ",").replace("-", "−")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("  đã lưu", name)


def hbar(ax, labels, values, colors, notes=None, fmt=pct):
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, color=colors, height=0.62, edgecolor="white", linewidth=2)
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)
    xmax = max(values) * 1.32
    ax.set_xlim(0, xmax)
    for yi, v, n in zip(y, values, notes or [None] * len(values)):
        ax.text(v + xmax * 0.01, yi, fmt(v) + (f"   {n}" if n else ""), va="center", color=TEXT, fontsize=9)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v * 100:.0f}%"))


def main():
    con = duckdb.connect(str(DB), read_only=True)
    e1 = json.loads((ROOT / "results" / "e1_compare_full_seed2026.json").read_text(encoding="utf-8"))
    p4 = json.loads((ROOT / "results" / "p4_ket_qua_full.json").read_text(encoding="utf-8"))

    # ---------------------------------------------------------------- H1: hết hàng và doanh số theo giờ
    h = con.execute("""
        SELECT u.i - 1 AS gio, avg(h.hours_so[u.i]::INT) AS ty_le_het, avg(h.hours_sale[u.i]) AS doanh_so
        FROM silver.hourly h, unnest(range(1, 25)) AS u(i) WHERE h.split = 'train' GROUP BY 1 ORDER BY 1""").df()
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 5.6), sharex=True)
    inbh = h.gio.between(6, 21)
    a1.bar(h.gio, h.ty_le_het, color=np.where(inbh, BLUE, "#cfcfcf"), width=0.8, edgecolor="white", linewidth=2)
    a1.set_title("Tỷ lệ chuỗi hết hàng theo giờ (train, 4,5 triệu dòng)", loc="left")
    a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for g in (7, 22):
        v = h.loc[h.gio == g, "ty_le_het"].iat[0]
        a1.annotate(f"{g}h: {pct(v)}", (g, v), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=9, color=TEXT)
    a1.text(13.5, a1.get_ylim()[1] * 0.92, "khung phân tích 6h–21h", ha="center", color=BLUE, fontsize=9)
    a2.bar(h.gio, h.doanh_so, color=np.where(inbh, BLUE, "#cfcfcf"), width=0.8, edgecolor="white", linewidth=2)
    a2.set_title("Doanh số trung bình theo giờ (đơn vị chuẩn hóa)", loc="left")
    a2.set_xticks(range(0, 24, 2), [f"{g}h" for g in range(0, 24, 2)])
    a2.set_xlabel("Giờ trong ngày")
    save(fig, "h1_het_hang_va_doanh_so_theo_gio.png")

    # ---------------------------------------------------------------- H2: nghịch lý bán chạy nên hết hàng
    p = con.execute("""
        SELECT f.so_level, count(*) AS n, avg(f.sale_obs / nullif(a.mean_sale_train, 0)) AS rel
        FROM silver.fact_daily f JOIN silver.series_attr a USING (series_id)
        WHERE f.split = 'train' AND a.mean_sale_train > 0 GROUP BY 1""").df()
    order = ["0", "1-4", "5-8", "9-12", "13-16"]
    p = p.set_index("so_level").loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    cols = [GRAY] + [BLUE] * 4
    ax.bar(range(5), p.rel, color=cols, width=0.62, edgecolor="white", linewidth=2)
    ax.axhline(1, color=TEXT2, linewidth=1, linestyle="--")
    ax.text(4.45, 1.02, "= mức trung bình của chính chuỗi", ha="right", va="bottom", color=TEXT2, fontsize=9)
    for i, (rel, n) in enumerate(zip(p["rel"].to_numpy(float), p["n"].to_numpy(float))):  # cột thứ i = mức thứ i
        ax.text(i, rel + 0.03, f"{rel:.2f}".replace(".", ","), ha="center", color=TEXT, fontsize=9)
        ax.text(i, 0.04, f"{n / 1e6:.2f} tr ngày".replace(".", ","), ha="center", color="white", fontsize=8)
    ax.set_xticks(range(5), [f"{o} giờ" for o in order])
    ax.set_xlabel("Số giờ hết hàng trong ngày (6h–21h)")
    ax.set_ylabel("Doanh số / trung bình của chuỗi")
    ax.set_title("Nghịch lý: ngày hết hàng 1–8 giờ lại bán NHIỀU hơn bình thường (nhu cầu tăng đột biến → hết hàng)", loc="left", fontsize=10)
    save(fig, "h2_nghich_ly_ban_chay.png")

    # ---------------------------------------------------------------- H3: so sánh 8 cách khôi phục (E1)
    names = {"1_khong_khoi_phuc": "Không khôi phục", "2_tb_ngay_du_hang_cua_chuoi": "TB ngày đủ hàng của chuỗi",
             "3_tb_cung_thu_cua_chuoi": "TB cùng thứ của chuỗi", "4_ty_trong_gio_theo_nganh": "Tỷ trọng giờ theo ngành",
             "5_ty_trong_gio_theo_chuoi": "Tỷ trọng giờ theo chuỗi", "6_ty_trong_gio_co_ve_nganh_k5": "Tỷ trọng giờ co về ngành (k=5)",
             "7_ty_trong_gio_co_ve_nganh_k20": "Tỷ trọng giờ co về ngành (k=20)",
             "8_ket_hop_ty_trong_va_tb_cung_thu": "KẾT HỢP tỷ trọng giờ + TB cùng thứ"}
    m = sorted(e1["methods"].items(), key=lambda kv: kv[1]["tat_ca"]["WAPE"])
    fig, ax = plt.subplots(figsize=(8, 4.2))
    hbar(ax, [names[k] for k, _ in m], [v["tat_ca"]["WAPE"] for _, v in m],
         [BLUE if k.startswith("8_") else GRAY for k, _ in m], [f"WPE {pct(v['tat_ca']['WPE'], True)}" for _, v in m])
    ax.set_title(f"E1 – Sai số khôi phục nhu cầu bị che (WAPE, {so(e1['n_test_days'])} ngày giả lập)", loc="left")
    ax.set_xlabel("WAPE (thấp hơn là tốt hơn)")
    save(fig, "h3_so_sanh_cach_khoi_phuc.png")

    # ---------------------------------------------------------------- H4: so sánh dự báo (E2)
    lab = {"lgbm_rec": "LightGBM – khôi phục KẾT HỢP", "lgbm_raw": "LightGBM – doanh số thô",
           "lgbm_l1": "LightGBM – dữ liệu mức 1", "lgbm_profile": "LightGBM – khôi phục tỷ trọng giờ",
           "last7_raw": "Trung bình 7 ngày (cách hiện tại)", "snaive_raw": "Cùng thứ tuần trước"}
    col = {"lgbm_rec": BLUE, "lgbm_l1": ORANGE}
    acc = sorted(p4["accuracy"].items(), key=lambda kv: kv[1]["WAPE"])
    fig, ax = plt.subplots(figsize=(8, 3.8))
    hbar(ax, [lab[k] for k, _ in acc], [v["WAPE"] for _, v in acc], [col.get(k, GRAY) for k, _ in acc],
         [f"WPE {pct(v['WPE'], True)}" for _, v in acc])
    ci = p4["bootstrap_WAPE_diff"]["rec - raw"]
    ax.set_title(f"E2 – Dự báo nhu cầu ngày mai, {so(p4['n_instock'])} dòng eval đủ hàng", loc="left")
    ax.set_xlabel(f"WAPE (thấp hơn là tốt hơn) · Khôi phục kết hợp − thô: KTC 95% [{pct(ci[0], True)}; {pct(ci[1], True)}]")
    save(fig, "h4_so_sanh_du_bao.png")

    # ---------------------------------------------------------------- H5: khi nào khôi phục có lợi
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, key, title, order_, labels_ in [
        (a1, "velocity_group", "Theo nhóm tốc độ bán", ["1", "2", "3", "4"], ["1\nchậm nhất", "2", "3", "4\nnhanh nhất"]),
        (a2, "sb_class", "Theo mẫu nhu cầu (Syntetos–Boylan)", ["deu", "that_thuong", "gian_doan", "cuc_bo"],
         ["đều", "thất thường", "gián đoạn", "cục bộ"])]:
        g = p4["by_group"][key]
        x = np.arange(len(order_))
        raw = [g[o]["lgbm_raw"]["WAPE"] for o in order_]
        rec = [g[o]["lgbm_rec"]["WAPE"] for o in order_]
        ax.bar(x - 0.19, raw, 0.36, color=GRAY, label="Doanh số thô", edgecolor="white", linewidth=2)
        ax.bar(x + 0.19, rec, 0.36, color=BLUE, label="Khôi phục kết hợp", edgecolor="white", linewidth=2)
        for xi, r, c in zip(x, raw, rec):
            d = c - r
            ax.text(xi + 0.19, c + 0.01, pct(d, True), ha="center", fontsize=8.5, color=TEXT)
        ax.set_xticks(x, labels_)
        ax.set_title(title, loc="left")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    a1.set_ylabel("WAPE (thấp hơn là tốt hơn)")
    a1.legend(loc="upper right", fontsize=9)
    fig.suptitle("Khôi phục nhu cầu giúp nhóm bán nhanh và nhu cầu gián đoạn; bất lợi cho nhóm bán chậm (số trên cột: chênh lệch WAPE)",
                 x=0.01, ha="left", fontsize=10, color=TEXT)
    save(fig, "h5_khi_nao_khoi_phuc_co_loi.png")

    # ---------------------------------------------------------------- H6: newsvendor
    ratios = ["1:1", "1:2", "1:4"]
    pols = [("b_newsvendor_tho", "Newsvendor – doanh số thô", GRAY), ("c_newsvendor_khoi_phuc", "Newsvendor – khôi phục kết hợp", BLUE),
            ("d_newsvendor_muc1", "Newsvendor – dữ liệu mức 1", ORANGE)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    x = np.arange(3)
    for i, (k, name, c) in enumerate(pols):
        cost = [p4["newsvendor"][r][k]["cost_vs_a"] for r in ratios]
        fill = [p4["newsvendor"][r][k]["fill_rate"] for r in ratios]
        a1.bar(x + (i - 1) * 0.26, cost, 0.24, color=c, label=name, edgecolor="white", linewidth=2)
        a2.bar(x + (i - 1) * 0.26, fill, 0.24, color=c, edgecolor="white", linewidth=2)
        if k.startswith("c_"):
            for xi, v in zip(x, cost):
                a1.text(xi, v + 0.015, f"{v:.2f}".replace(".", ","), ha="center", fontsize=9, color=TEXT)
    a1.axhline(1, color=TEXT2, linestyle="--", linewidth=1)
    a1.text(2.45, 1.01, "cách hiện tại = 1,00", ha="right", va="bottom", fontsize=8.5, color=TEXT2)
    a1.set_ylim(0, 1.12)
    a1.set_title("Chi phí so với nhập bằng TB 7 ngày", loc="left")
    a2.set_title("Tỷ lệ đáp ứng nhu cầu", loc="left")
    fill_a = p4["newsvendor"]["1:1"]["a_trung_binh_7_ngay"]["fill_rate"]
    a2.axhline(fill_a, color=TEXT2, linestyle="--", linewidth=1)
    # nhãn đặt ở khoảng trống phía trên (cột cao nhất ~95%) để không che cột nào
    a2.text(-0.45, 0.985, f"đường đứt nét: cách hiện tại = {pct(fill_a)}", ha="left", va="top",
            fontsize=8.5, color=TEXT2)
    a2.set_ylim(0.7, 1.0)
    a2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    for ax in (a1, a2):
        ax.set_xticks(x, [f"Co:Cu = {r}" for r in ratios])
    fig.legend(*a1.get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=9, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("E6 – Quyết định nhập hàng trên 206.562 dòng eval đủ hàng", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "h6_newsvendor.png", dpi=200, facecolor="white")
    plt.close(fig)
    print("  đã lưu h6_newsvendor.png")

    # ---------------------------------------------------------------- H7: ví dụ một chuỗi
    sid = con.execute("""
        SELECT series_id FROM silver.series_attr
        WHERE velocity_group = 4 AND stockout_day_rate_train BETWEEN 0.45 AND 0.55
        ORDER BY mean_sale_train DESC LIMIT 1""").fetchone()
    sid = sid[0] if sid else 0
    s = con.execute(f"""SELECT d.date, d.sale_obs, d.demand_rec, d.so_hours, s.store_id, s.product_id
                        FROM silver.demand d JOIN silver.dim_series s USING (series_id)
                        WHERE series_id = {sid} AND d.split = 'train' ORDER BY d.date""").df()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(s.date, s.demand_rec, color=BLUE, linewidth=2, label="Nhu cầu đã khôi phục")
    ax.plot(s.date, s.sale_obs, color=GRAY, linewidth=2, label="Doanh số quan sát")
    het = s[s.so_hours > 0]
    ax.scatter(het.date, het.sale_obs, s=22, color=RED, zorder=3, edgecolor="white", linewidth=1, label="Ngày có hết hàng")
    ax.set_title(f"Ví dụ: cửa hàng {s.store_id.iat[0]}, sản phẩm {s.product_id.iat[0]} – hết hàng "
                 f"{(s.so_hours > 0).mean():.0%} số ngày, nhu cầu bị mất {(s.demand_rec - s.sale_obs).sum() / s.demand_rec.sum():.0%}",
                 loc="left")
    ax.set_ylabel("Đơn vị chuẩn hóa")
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d/%m"))
    ax.legend(loc="lower right", ncol=3, fontsize=9)
    save(fig, "h7_vi_du_mot_chuoi.png")

    # ---------------------------------------------------------------- H8: độ phủ phân vị
    qs = [("0.500", 0.5), ("0.667", 2 / 3), ("0.800", 0.8)]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(3)
    for i, (tag, name, c) in enumerate([("raw", "Doanh số thô", GRAY), ("rec", "Khôi phục kết hợp", BLUE), ("l1", "Dữ liệu mức 1", ORANGE)]):
        v = [p4["coverage"][f"lgbm_q{q}_{tag}"] for q, _ in qs]
        ax.bar(x + (i - 1) * 0.26, v, 0.24, color=c, label=name, edgecolor="white", linewidth=2)
        if tag == "rec":
            for xi, vv in zip(x, v):
                ax.text(float(xi), vv + 0.015, pct(vv), ha="center", fontsize=9, color=TEXT)
    for xi, (_, nominal) in zip(x, qs):
        ax.hlines(nominal, xi - 0.42, xi + 0.42, color=TEXT, linewidth=1.5, linestyle="--")
    ax.set_xticks(x, ["P50 (mục tiêu 50%)", "P67 (mục tiêu 66,7%)", "P80 (mục tiêu 80%)"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_ylim(0, 1)
    ax.set_ylabel("Tỷ lệ ngày nhu cầu ≤ phân vị dự báo")
    ax.set_title("Độ phủ thực tế của dự báo phân vị (vạch đứt = mục tiêu): học từ dữ liệu thô luôn dưới mục tiêu", loc="left")
    ax.legend(loc="upper left", fontsize=9)
    save(fig, "h8_do_phu_phan_vi.png")
    con.close()
    print(f"Xong: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
