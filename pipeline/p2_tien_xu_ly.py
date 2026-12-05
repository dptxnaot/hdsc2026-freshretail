"""BƯỚC 3 – Tiền xử lý 5 nhóm ngay trong kho DuckDB (lớp SILVER).

Đọc bronze.sales, ghi ra schema silver:
  ① Làm sạch      silver.dq_report      bảng kiểm tra chất lượng (số dòng ảnh hưởng, cách xử lý)
                  discount ≤ 0 hoặc > 1 → NULL + cờ discount_bad
  ② Tích hợp      silver.dim_store, silver.dim_product, silver.dim_date, silver.dim_series
                  silver.fact_daily     1 dòng = 1 chuỗi × 1 ngày (train + eval, cột split)
  ③ Biến đổi      discount_depth, rain_level, so_level, velocity_group (chỉ tính trên train)
  ④ Rút gọn       kiểu DATE, SMALLINT/TINYINT; giữ đủ 50.000 chuỗi; mảng giờ tách sang silver.hourly
  ⑤ Chuỗi thời gian
                  khung giờ 6..21, so_hours, first_so_hour; phân loại Syntetos–Boylan (train);
                  cờ ngoại lai Hampel (chỉ ngày đủ hàng, cửa sổ 7 ngày, điều kiện khi MAD = 0)

Chạy (sau p1_nap_kho.py):
    python pipeline/p2_tien_xu_ly.py
"""
import sys

# In được tiếng Việt khi chạy trong IDE / terminal không dùng UTF-8
import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")
import time
from pathlib import Path

import duckdb

from kho import open_db, scalar
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "warehouse" / "freshretail.duckdb"
BH = "[7:22]"   # giờ 6..21 trong mảng DuckDB (đánh số từ 1, lấy cả hai đầu)
BH22 = "[7:23]"  # giờ 6..22, chỉ dùng để chứng minh định nghĩa sai


def step(msg, t0):
    print(f"[{time.time()-t0:5.0f}s] {msg}")


def main():
    t0 = time.time()
    con = open_db(DB_PATH)
    con.execute("CREATE SCHEMA IF NOT EXISTS silver")
    n_rows = scalar(con, "SELECT count(*) FROM bronze.sales")

    # ------------------------------------------------------------ ① LÀM SẠCH: kiểm tra chất lượng
    checks = [
        ("Dòng trùng khóa (cửa hàng, sản phẩm, ngày, split)",
         "SELECT count(*) - count(DISTINCT (store_id, product_id, dt, split)) FROM bronze.sales",
         "Không cần xử lý"),
        ("Ô rỗng (NULL) ở mọi cột",
         "SELECT sum(" + " + ".join(f"({c} IS NULL)::INT" for c in [
             "city_id", "store_id", "product_id", "dt", "sale_amount", "hours_sale", "hours_stock_status",
             "stock_hour6_22_cnt", "discount", "holiday_flag", "activity_flag", "precpt",
             "avg_temperature", "avg_humidity", "avg_wind_level"]) + ") FROM bronze.sales",
         "Không cần điền"),
        ("Mảng giờ không đủ 24 phần tử",
         "SELECT count(*) FROM bronze.sales WHERE len(hours_sale) <> 24 OR len(hours_stock_status) <> 24",
         "Không cần xử lý"),
        ("Tổng 24 giờ ≠ sale_amount (lệch > 0,01)",
         "SELECT count(*) FROM bronze.sales WHERE abs(list_sum(hours_sale) - sale_amount) > 0.01",
         "Mảng giờ là nguồn chuẩn"),
        ("stock_hour6_22_cnt ≠ số giờ hết hàng ở giờ 6..21",
         f"SELECT count(*) FROM bronze.sales WHERE list_sum(hours_stock_status{BH}) <> stock_hour6_22_cnt",
         "Định nghĩa đúng: giờ 6..21 (16 giờ)"),
        ("(Đối chứng) nếu đếm cả giờ 22",
         f"SELECT count(*) FROM bronze.sales WHERE list_sum(hours_stock_status{BH22}) <> stock_hour6_22_cnt",
         "Chứng minh không dùng giờ 6..22"),
        ("Doanh số âm", "SELECT count(*) FROM bronze.sales WHERE sale_amount < 0 OR list_min(hours_sale) < 0",
         "Không cần xử lý"),
        ("Cờ / trạng thái ngoài {0, 1}",
         "SELECT count(*) FROM bronze.sales WHERE holiday_flag NOT IN (0,1) OR activity_flag NOT IN (0,1) "
         "OR list_min(hours_stock_status) < 0 OR list_max(hours_stock_status) > 1", "Không cần xử lý"),
        ("discount = 0 (giá bằng 0)", "SELECT count(*) FROM bronze.sales WHERE discount <= 0",
         "Chuyển thành NULL + cờ discount_bad"),
        ("discount > 1 (giá cao hơn giá gốc)", "SELECT count(*) FROM bronze.sales WHERE discount > 1",
         "Chuyển thành NULL + cờ discount_bad"),
        ("Cửa hàng thuộc hơn 1 thành phố",
         "SELECT count(*) FROM (SELECT store_id FROM bronze.sales GROUP BY 1 HAVING count(DISTINCT city_id) > 1)",
         "Không cần xử lý"),
        ("Sản phẩm thuộc hơn 1 ngành cấp 3",
         "SELECT count(*) FROM (SELECT product_id FROM bronze.sales GROUP BY 1 HAVING count(DISTINCT third_category_id) > 1)",
         "Không cần xử lý"),
        ("Ngành cấp 3 thuộc hơn 1 ngành cấp 2 / cấp 2 thuộc hơn 1 cấp 1",
         "SELECT (SELECT count(*) FROM (SELECT third_category_id FROM bronze.sales GROUP BY 1 HAVING count(DISTINCT second_category_id) > 1))"
         " + (SELECT count(*) FROM (SELECT second_category_id FROM bronze.sales GROUP BY 1 HAVING count(DISTINCT first_category_id) > 1))",
         "Không cần xử lý"),
        ("Chuỗi thiếu ngày (train ≠ 90, eval ≠ 7)",
         "SELECT count(*) FROM (SELECT split, store_id, product_id, count(*) n FROM bronze.sales GROUP BY ALL) "
         "WHERE (split = 'train' AND n <> 90) OR (split = 'eval' AND n <> 7)", "Không cần lấp lưới"),
        ("Doanh số rơi vào giờ đánh dấu hết hàng (‰ tổng doanh số)",
         "SELECT round(1000 * sum(list_sum([hours_sale[i] * hours_stock_status[i] for i in range(1, 25)])) "
         "/ sum(sale_amount), 1) FROM bronze.sales",
         "Giữ nguyên; khi khôi phục lấy max(quan sát, ước lượng)"),
    ]
    rows = []
    for name, sql, action in checks:
        v = scalar(con, sql)
        rows.append({"kiem_tra": name, "ket_qua": float(v), "xu_ly": action})
    hol = con.execute("""
        SELECT isodow(strptime(dt, '%Y-%m-%d')) AS d, avg(holiday_flag) AS r
        FROM bronze.sales GROUP BY 1 ORDER BY 1""").df()
    rows.append({"kiem_tra": "holiday_flag = 1 vào thứ 7 / chủ nhật (%)",
                 "ket_qua": float(round(100 * hol.loc[hol.d == 6, "r"].iat[0])),
                 "xu_ly": f"Chủ nhật {100 * hol.loc[hol.d == 7, 'r'].iat[0]:.0f}% → tách is_weekend, is_holiday"})
    dq = pd.DataFrame(rows)
    dq.insert(0, "stt", range(1, len(dq) + 1))
    con.execute("CREATE OR REPLACE TABLE silver.dq_report AS SELECT * FROM dq")
    step("① Kiểm tra chất lượng xong", t0)
    print(dq[["stt", "kiem_tra", "ket_qua"]].to_string(index=False))

    # ------------------------------------------------------------ ② TÍCH HỢP: bảng Dim
    con.execute("""
        CREATE OR REPLACE TABLE silver.dim_series AS
        SELECT (dense_rank() OVER (ORDER BY store_id, product_id) - 1)::INTEGER AS series_id, store_id, product_id
        FROM (SELECT DISTINCT store_id, product_id FROM bronze.sales)""")
    con.execute("""
        CREATE OR REPLACE TABLE silver.dim_store AS
        SELECT store_id, any_value(city_id) AS city_id, count(DISTINCT product_id) AS so_san_pham
        FROM bronze.sales GROUP BY store_id""")
    con.execute("""
        CREATE OR REPLACE TABLE silver.dim_product AS
        SELECT product_id, any_value(management_group_id) AS management_group_id,
               any_value(first_category_id) AS first_category_id, any_value(second_category_id) AS second_category_id,
               any_value(third_category_id) AS third_category_id
        FROM bronze.sales GROUP BY product_id""")
    con.execute("""
        CREATE OR REPLACE TABLE silver.dim_date AS
        SELECT d AS date, any_value(split) AS split, (isodow(d) - 1)::TINYINT AS dow,
               (isodow(d) >= 6)::TINYINT AS is_weekend,
               (max(holiday_flag) = 1 AND isodow(d) <= 5)::TINYINT AS is_holiday,
               max(holiday_flag)::TINYINT AS holiday_flag_goc
        FROM (SELECT strptime(dt, '%Y-%m-%d')::DATE AS d, split, holiday_flag FROM bronze.sales)
        GROUP BY d ORDER BY d""")
    step("② Bảng Dim xong", t0)

    # ------------------------------------------------------------ ②③④⑤ Bảng Fact theo ngày + mảng giờ
    con.execute(f"""
        CREATE OR REPLACE TABLE silver.fact_daily AS
        SELECT b.split, s.series_id, b.store_id, b.product_id,
               strptime(b.dt, '%Y-%m-%d')::DATE AS date,
               d.dow, d.is_weekend, d.is_holiday,
               list_sum(b.hours_sale)::DOUBLE                       AS sale_obs,
               list_sum(b.hours_sale{BH})::DOUBLE                   AS sale_bh,
               list_sum(b.hours_stock_status{BH})::TINYINT          AS so_hours,
               CASE WHEN list_sum(b.hours_stock_status{BH}) > 0
                    THEN (list_position(b.hours_stock_status{BH}, 1) + 5)::TINYINT END AS first_so_hour,
               CASE WHEN b.discount <= 0 OR b.discount > 1 THEN NULL ELSE b.discount END AS discount,
               (b.discount <= 0 OR b.discount > 1)::TINYINT         AS discount_bad,
               1 - CASE WHEN b.discount <= 0 OR b.discount > 1 THEN NULL ELSE b.discount END AS discount_depth,
               b.activity_flag::TINYINT AS activity_flag,
               b.precpt, b.avg_temperature, b.avg_humidity, b.avg_wind_level,
               CASE WHEN b.precpt <= 0.1 THEN 'khong_mua' WHEN b.precpt <= 5 THEN 'mua_nho'
                    WHEN b.precpt <= 15 THEN 'mua_vua' ELSE 'mua_to' END AS rain_level,
               CASE WHEN list_sum(b.hours_stock_status{BH}) = 0 THEN '0'
                    WHEN list_sum(b.hours_stock_status{BH}) <= 4 THEN '1-4'
                    WHEN list_sum(b.hours_stock_status{BH}) <= 8 THEN '5-8'
                    WHEN list_sum(b.hours_stock_status{BH}) <= 12 THEN '9-12' ELSE '13-16' END AS so_level
        FROM bronze.sales b
        JOIN silver.dim_series s USING (store_id, product_id)
        JOIN silver.dim_date d ON d.date = strptime(b.dt, '%Y-%m-%d')::DATE
        ORDER BY s.series_id, date""")
    con.execute("""
        CREATE OR REPLACE TABLE silver.hourly AS
        SELECT b.split, s.series_id, strptime(b.dt, '%Y-%m-%d')::DATE AS date,
               b.hours_sale, list_transform(b.hours_stock_status, lambda x: x = 1) AS hours_so
        FROM bronze.sales b JOIN silver.dim_series s USING (store_id, product_id)
        ORDER BY s.series_id, date""")
    step("②③④ Bảng fact_daily và hourly xong", t0)

    # ------------------------------------------------------------ ③⑤ Thuộc tính chuỗi (chỉ học trên train)
    con.execute("""
        CREATE OR REPLACE TABLE silver.series_attr AS
        WITH t AS (SELECT * FROM silver.fact_daily WHERE split = 'train'),
        a AS (
            SELECT series_id,
                   avg(sale_obs) AS mean_sale_train,
                   count(*) FILTER (WHERE so_hours = 0) AS n_full_days_train,
                   avg((so_hours > 0)::INT) AS stockout_day_rate_train,
                   count(*) / nullif(count(*) FILTER (WHERE sale_obs > 0), 0) AS adi,
                   power(stddev_pop(sale_obs) FILTER (WHERE sale_obs > 0)
                         / nullif(avg(sale_obs) FILTER (WHERE sale_obs > 0), 0), 2) AS cv2
            FROM t GROUP BY series_id)
        SELECT *,
               ntile(4) OVER (ORDER BY mean_sale_train)::TINYINT AS velocity_group,
               CASE WHEN adi IS NULL THEN 'khong_ban'
                    WHEN adi < 1.32 AND cv2 < 0.49 THEN 'deu'
                    WHEN adi < 1.32 THEN 'that_thuong'
                    WHEN cv2 < 0.49 THEN 'gian_doan' ELSE 'cuc_bo' END AS sb_class,
               (n_full_days_train < 14)::TINYINT AS it_du_lieu
        FROM a""")
    step("③⑤ Thuộc tính chuỗi (nhóm bán nhanh/chậm, Syntetos–Boylan) xong", t0)

    # ------------------------------------------------------------ ⑤ Ngoại lai Hampel (train, chỉ ngày đủ hàng)
    f = con.execute("""SELECT series_id, date, sale_obs, so_hours, discount_depth, activity_flag, is_holiday
                       FROM silver.fact_daily WHERE split = 'train' ORDER BY series_id, date""").df()
    n_s, n_d = f.series_id.max() + 1, f.date.nunique()
    X = np.where(f.so_hours.to_numpy() == 0, f.sale_obs.to_numpy(), np.nan).reshape(n_s, n_d)
    W = sliding_window_view(np.pad(X, ((0, 0), (3, 3)), constant_values=np.nan), 7, axis=1)
    enough = (~np.isnan(W)).sum(2) >= 3
    with np.errstate(all="ignore"):
        import warnings
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(W, axis=2)
        dev = np.abs(W - med[:, :, None])
        mad = 1.4826 * np.nanmedian(dev, axis=2)
        mean_ad = 1.2533 * np.nanmean(dev, axis=2)
    scale = np.where(mad > 0, mad, mean_ad)            # MAD = 0 → dùng độ lệch tuyệt đối trung bình
    score = np.abs(X - med) / np.where(scale > 0, scale, np.nan)
    is_out = (score > 3) & enough & ~np.isnan(X)
    f["hampel_score"] = score.reshape(-1)
    f["is_outlier"] = is_out.reshape(-1).astype("int8")
    event = (f.discount_depth.fillna(0) > 0) | (f.activity_flag == 1) | (f.is_holiday == 1)
    loai = pd.Series(np.where(event.to_numpy(), "co_ly_do", "chua_ro"), index=f.index)
    f["outlier_type"] = loai.where(f["is_outlier"] == 1)  # không phải ngoại lai → NULL
    out = f[["series_id", "date", "hampel_score", "is_outlier", "outlier_type"]]
    con.execute("CREATE OR REPLACE TABLE silver.outliers AS SELECT * FROM out")
    n_full = int((f.so_hours == 0).sum())
    n_out = int(f.is_outlier.sum())
    n_unexp = int((f.outlier_type == "chua_ro").sum())
    n_mad0 = int(np.isnan(np.where(mad > 0, 1, np.nan)).all(1).sum())
    step("⑤ Ngoại lai Hampel xong", t0)

    extra = pd.DataFrame([
        {"kiem_tra": "Ngày đủ hàng được xét ngoại lai (train)", "ket_qua": n_full, "xu_ly": "Chỉ xét ngày so_hours = 0"},
        {"kiem_tra": "Ngày bị gắn cờ ngoại lai", "ket_qua": n_out, "xu_ly": "Gắn cờ, giữ nguyên giá trị"},
        {"kiem_tra": "  trong đó chưa rõ lý do (không khuyến mãi/giảm giá/lễ)", "ket_qua": n_unexp, "xu_ly": "Gắn cờ để xem lại"},
        {"kiem_tra": "Chuỗi có MAD = 0 ở mọi cửa sổ", "ket_qua": n_mad0, "xu_ly": "Dùng độ lệch tuyệt đối trung bình"},
    ])
    extra.insert(0, "stt", range(len(dq) + 1, len(dq) + 1 + len(extra)))
    con.execute("INSERT INTO silver.dq_report SELECT * FROM extra")

    # ------------------------------------------------------------ Tóm tắt
    print("\nKết quả ngoại lai:")
    print(extra[["kiem_tra", "ket_qua"]].to_string(index=False))
    print("\nSố dòng các bảng lớp SILVER:")
    for t in ["dim_series", "dim_store", "dim_product", "dim_date", "series_attr", "fact_daily", "hourly", "outliers", "dq_report"]:
        print(f"  silver.{t:12s} {scalar(con, f'SELECT count(*) FROM silver.{t}'):>10,}")
    print("\nPhân loại Syntetos–Boylan (train):")
    print(con.execute("SELECT sb_class, count(*) n, round(100*count(*)/sum(count(*)) OVER (), 1) pct "
                      "FROM silver.series_attr GROUP BY 1 ORDER BY n DESC").df().to_string(index=False))
    fd = scalar(con, "SELECT count(*) FROM silver.fact_daily")
    assert fd == n_rows, "fact_daily phải có đúng số dòng của bronze"
    con.close()
    step(f"XONG Bước 3. fact_daily {fd:,} dòng = bronze {n_rows:,} dòng", t0)


if __name__ == "__main__":
    main()
