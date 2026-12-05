"""Chuẩn bị dữ liệu gọn cho web app (chạy 1 lần sau run_all.py, khoảng 1 phút).

    python app/chuan_bi_du_lieu.py

Đọc kho DuckDB (warehouse/freshretail.duckdb) và kết quả trong results/, ghi ra results/app/:
    chuoi.parquet        50.000 chuỗi: cửa hàng, sản phẩm, ngành, nhóm tốc độ bán, mẫu nhu cầu
    ngay_train.parquet   4,5 triệu dòng theo ngày (kiểu số gọn, SẮP XẾP THEO CỬA HÀNG để lọc nhanh)
    du_bao.parquet       350.000 dòng dự báo eval (kiểu float32)
    gio_cua_hang.parquet tỷ lệ hết hàng và doanh số TB theo giờ 6..21 của từng cửa hàng
    cua_hang.parquet     tóm tắt 898 cửa hàng
    dq.parquet           20 kiểm tra chất lượng dữ liệu
    gio_ngay.parquet     doanh số và hết hàng từng giờ 6..21 của mọi chuỗi, 90 ngày train (để app chạy không cần kho)
App không tính lại mô hình: mọi con số đều đọc từ kết quả của pipeline.
"""
import io
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "app"
DB = ROOT / "warehouse" / "freshretail.duckdb"


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    rec = (RES / "recovered_train_full.parquet").as_posix()
    fc = (RES / "forecast_eval_full.parquet").as_posix()
    o = OUT.as_posix()

    con.sql(f"""
        COPY (SELECT s.series_id AS series, s.store_id::SMALLINT AS store_id, s.product_id::SMALLINT AS product_id,
                     st.city_id::SMALLINT AS city_id, p.first_category_id::SMALLINT AS nganh1,
                     p.second_category_id::SMALLINT AS nganh2, p.third_category_id::SMALLINT AS nganh3,
                     a.velocity_group, a.sb_class, a.stockout_day_rate_train::FLOAT AS ty_le_ngay_het_hang,
                     a.mean_sale_train::FLOAT AS doanh_so_tb
              FROM silver.dim_series s
              JOIN silver.series_attr a USING (series_id)
              JOIN silver.dim_product p USING (product_id)
              JOIN silver.dim_store st USING (store_id)
              ORDER BY series)
        TO '{o}/chuoi.parquet' (FORMAT parquet)""")

    con.sql(f"""
        COPY (SELECT series, store_id::SMALLINT AS store_id, product_id::SMALLINT AS product_id, dt::DATE AS dt,
                     sale_obs::FLOAT AS sale_obs, demand_rec::FLOAT AS demand_rec, lost::FLOAT AS lost,
                     so_hours::TINYINT AS so_hours, activity_flag::TINYINT AS khuyen_mai
              FROM read_parquet('{rec}') ORDER BY store_id, product_id, dt)
        TO '{o}/ngay_train.parquet' (FORMAT parquet, ROW_GROUP_SIZE 100000)""")

    cols = ", ".join(f'"{c}"::FLOAT AS "{c}"' for c in
                     ["sale_obs", "demand_rec", "last7_raw", "snaive_raw", "lgbm_raw", "lgbm_profile", "lgbm_rec", "lgbm_l1",
                      "lgbm_q0.500_raw", "lgbm_q0.667_raw", "lgbm_q0.800_raw",
                      "lgbm_q0.500_rec", "lgbm_q0.667_rec", "lgbm_q0.800_rec",
                      "lgbm_q0.500_l1", "lgbm_q0.667_l1", "lgbm_q0.800_l1"])
    con.sql(f"""
        COPY (SELECT f.series, c.store_id, c.product_id, f.dt::DATE AS dt, f.so_hours::TINYINT AS so_hours, {cols}
              FROM read_parquet('{fc}') f JOIN read_parquet('{o}/chuoi.parquet') c USING (series)
              ORDER BY c.store_id, c.product_id, dt)
        TO '{o}/du_bao.parquet' (FORMAT parquet)""")

    # Hồ sơ giờ của từng cửa hàng (train, giờ kinh doanh 6..21)
    con.sql(f"""
        COPY (WITH h AS (
                SELECT d.store_id, u.i - 1 AS gio, h.hours_sale[u.i] AS sale, h.hours_so[u.i]::INT AS so
                FROM silver.hourly h JOIN silver.dim_series d USING (series_id), unnest(range(7, 23)) AS u(i)
                WHERE h.split = 'train')
              SELECT store_id::SMALLINT AS store_id, gio::TINYINT AS gio, avg(sale)::FLOAT AS doanh_so_tb,
                     avg(so)::FLOAT AS ty_le_het_hang
              FROM h GROUP BY ALL ORDER BY ALL)
        TO '{o}/gio_cua_hang.parquet' (FORMAT parquet)""")

    con.sql(f"""
        COPY (WITH h AS (
                SELECT u.i - 1 AS gio, h.hours_sale[u.i] AS sale, h.hours_so[u.i]::INT AS so
                FROM silver.hourly h, unnest(range(7, 23)) AS u(i) WHERE h.split = 'train')
              SELECT gio::TINYINT AS gio, avg(sale)::FLOAT AS doanh_so_tb, avg(so)::FLOAT AS ty_le_het_hang
              FROM h GROUP BY ALL ORDER BY ALL)
        TO '{o}/gio_toan_chuoi.parquet' (FORMAT parquet)""")

    con.sql(f"""
        COPY (SELECT store_id, any_value(c.city_id) AS city_id, count(DISTINCT product_id) AS so_san_pham,
                     avg((so_hours > 0)::INT)::FLOAT AS ty_le_ngay_het_hang,
                     (sum(lost) / sum(demand_rec))::FLOAT AS ty_le_nhu_cau_mat,
                     sum(lost)::FLOAT AS nhu_cau_mat, sum(demand_rec)::FLOAT AS nhu_cau
              FROM read_parquet('{o}/ngay_train.parquet') JOIN read_parquet('{o}/chuoi.parquet') c USING (series, store_id, product_id)
              GROUP BY store_id ORDER BY store_id)
        TO '{o}/cua_hang.parquet' (FORMAT parquet)""")

    con.sql(f"COPY (SELECT * FROM silver.dq_report ORDER BY stt) TO '{o}/dq.parquet' (FORMAT parquet)")

    # Doanh số và trạng thái hết hàng từng giờ 6..21 của mọi chuỗi trong 90 ngày train, cho biểu đồ
    # "một ngày theo giờ" ở trang Sản phẩm. Nhờ file này app chạy được khi không có kho DuckDB (Streamlit Cloud).
    con.sql(f"""
        COPY (SELECT series_id AS series, date AS dt, hours_sale[7:22]::FLOAT[] AS doanh_so, hours_so[7:22] AS het_hang
              FROM silver.hourly WHERE split = 'train' ORDER BY series_id, date)
        TO '{o}/gio_ngay.parquet' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)""")

    # Kiểm tra nhanh: số dòng phải khớp nguồn
    n = {f: con.sql(f"SELECT count(*) FROM read_parquet('{o}/{f}.parquet')").fetchall()[0][0]
         for f in ["chuoi", "ngay_train", "du_bao", "gio_cua_hang", "cua_hang", "dq", "gio_ngay"]}
    assert n["chuoi"] == 50_000 and n["ngay_train"] == 4_500_000 and n["du_bao"] == 350_000, n
    assert n["gio_ngay"] == 4_500_000, n
    assert n["cua_hang"] == 898 and n["gio_cua_hang"] == 898 * 16, n
    print("Đã ghi results/app/:", n, f"({time.time() - t0:.0f} giây)")


if __name__ == "__main__":
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
