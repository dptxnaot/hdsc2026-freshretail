"""BƯỚC 6 – Đẩy lớp GOLD từ kho DuckDB sang SQL Server (kho phục vụ Power BI).

1. DuckDB xuất các bảng gold ra CSV (warehouse/gold/*.csv)
2. Tạo database FreshRetailDW, schema dw / ml / bi, các bảng Dim + Fact
3. Nạp bằng bcp (nhanh, hàng triệu dòng)
4. Tạo khóa ngoại, columnstore index, các view bi.* cho Power BI
   (trước khi xuất: chặn NaN/vô cực và ký tự phân cách '|' / xuống dòng trong dữ liệu – bcp không hiểu dấu nháy CSV)
5. ĐỐI SOÁT: số dòng mọi bảng và tổng các cột chính (sai số tương đối ≤ 1e-6) giữa DuckDB và SQL Server
   → ml.ReconcileLog; lệch thì thoát với mã lỗi 1 để run_all.py dừng lại

Cần: SQL Server đang chạy (Start-Service MSSQLSERVER bằng quyền admin), sqlcmd và bcp.
Chạy (sau p4_train_kiem_dinh.py):
    python pipeline/p5_day_sqlserver.py                 # xuất + nạp + đối soát
    python pipeline/p5_day_sqlserver.py --export-only   # chỉ xuất CSV, không cần SQL Server
"""
import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "pipeline"))
from kho import connect, scalar  # noqa: E402

# bcp không mở được đường dẫn có ký tự Unicode (ví dụ "Đăng ký dự thi") → dùng thư mục tạm không dấu khi cần
GOLD = ROOT / "warehouse" / "gold"
if not str(GOLD).isascii():
    GOLD = Path(tempfile.gettempdir()) / "freshretail_gold"
DB = "FreshRetailDW"

# Tên bảng SQL Server -> (câu SELECT trên DuckDB, DDL cột)
TABLES = {
    "dw.DimStore": ("SELECT store_id, city_id, so_san_pham FROM silver.dim_store ORDER BY store_id",
                    "store_id INT NOT NULL PRIMARY KEY, city_id INT NOT NULL, so_san_pham INT"),
    "dw.DimProduct": ("""SELECT product_id, management_group_id, first_category_id, second_category_id, third_category_id
                         FROM silver.dim_product ORDER BY product_id""",
                      "product_id INT NOT NULL PRIMARY KEY, management_group_id INT, first_category_id INT, "
                      "second_category_id INT, third_category_id INT"),
    "dw.DimDate": ("SELECT date, split, dow, is_weekend, is_holiday, holiday_flag_goc FROM silver.dim_date ORDER BY date",
                   "[date] DATE NOT NULL PRIMARY KEY, split VARCHAR(5), dow TINYINT, is_weekend TINYINT, "
                   "is_holiday TINYINT, holiday_flag_goc TINYINT"),
    "dw.DimSeries": ("""SELECT s.series_id, s.store_id, s.product_id, a.mean_sale_train, a.n_full_days_train,
                               a.stockout_day_rate_train, a.velocity_group, a.sb_class, a.it_du_lieu
                        FROM silver.dim_series s JOIN silver.series_attr a USING (series_id) ORDER BY series_id""",
                     "series_id INT NOT NULL PRIMARY KEY, store_id INT NOT NULL, product_id INT NOT NULL, "
                     "mean_sale_train FLOAT, n_full_days_train INT, stockout_day_rate_train FLOAT, velocity_group TINYINT, "
                     "sb_class VARCHAR(20), it_du_lieu TINYINT"),
    "dw.FactDaily": ("""SELECT f.series_id, f.date, f.split, d.sale_obs, d.demand_rec, d.demand_profile, d.lost,
                               f.so_hours, f.first_so_hour, f.discount, f.discount_bad, f.discount_depth, f.activity_flag,
                               f.precpt, f.avg_temperature, f.avg_humidity, f.avg_wind_level, f.rain_level, f.so_level,
                               coalesce(o.is_outlier, 0) AS is_outlier, o.outlier_type
                        FROM silver.fact_daily f JOIN silver.demand d USING (series_id, date)
                        LEFT JOIN silver.outliers o USING (series_id, date) ORDER BY f.series_id, f.date""",
                     "series_id INT NOT NULL, [date] DATE NOT NULL, split VARCHAR(5), sale_obs FLOAT, demand_rec FLOAT, "
                     "demand_profile FLOAT, lost FLOAT, so_hours TINYINT, first_so_hour TINYINT, discount FLOAT, "
                     "discount_bad TINYINT, discount_depth FLOAT, activity_flag TINYINT, precpt FLOAT, avg_temperature FLOAT, "
                     "avg_humidity FLOAT, avg_wind_level FLOAT, rain_level VARCHAR(12), so_level VARCHAR(6), "
                     "is_outlier TINYINT, outlier_type VARCHAR(10)"),
    "dw.FactHourProfile": ("""
        WITH h AS (SELECT h.series_id, h.split, u.i - 1 AS hour, h.hours_sale[u.i] AS sale, h.hours_so[u.i]::INT AS so
                   FROM silver.hourly h, unnest(range(1, 25)) AS u(i) WHERE h.split = 'train')
        SELECT p.first_category_id, h.hour, avg(h.sale) AS doanh_so_tb, avg(h.so) AS ty_le_het_hang, count(*) AS so_quan_sat
        FROM h JOIN silver.dim_series s USING (series_id) JOIN silver.dim_product p ON p.product_id = s.product_id
        GROUP BY ALL ORDER BY 1, 2""",
                           "first_category_id INT NOT NULL, [hour] TINYINT NOT NULL, doanh_so_tb FLOAT, "
                           "ty_le_het_hang FLOAT, so_quan_sat BIGINT"),
    "ml.FactForecast": ("""SELECT run_id, series AS series_id, dt::DATE AS date, sale_obs, demand_rec, so_hours,
                                  last7_raw, lgbm_raw, lgbm_rec, "lgbm_q0.500_rec" AS p50, "lgbm_q0.667_rec" AS p67,
                                  "lgbm_q0.800_rec" AS p80
                           FROM ml.forecast ORDER BY series, dt""",
                        "run_id VARCHAR(40), series_id INT NOT NULL, [date] DATE NOT NULL, sale_obs FLOAT, demand_rec FLOAT, "
                        "so_hours TINYINT, last7_raw FLOAT, lgbm_raw FLOAT, lgbm_rec FLOAT, p50 FLOAT, p67 FLOAT, p80 FLOAT"),
    "ml.ModelRun": ("SELECT run_id, step, finished_at, seconds, params FROM ml.run_log ORDER BY finished_at",
                    "run_id VARCHAR(40), step VARCHAR(40), finished_at DATETIME2, seconds FLOAT, params NVARCHAR(MAX)"),
    "ml.Metrics": ("SELECT run_id, thi_nghiem, phuong_phap, pham_vi, chi_so, gia_tri FROM ml.metrics",
                   "run_id VARCHAR(40), thi_nghiem NVARCHAR(40), phuong_phap NVARCHAR(40), pham_vi NVARCHAR(40), "
                   "chi_so NVARCHAR(40), gia_tri FLOAT"),
    "ml.DQReport": ("SELECT stt, kiem_tra, ket_qua, xu_ly FROM silver.dq_report ORDER BY stt",
                    "stt INT, kiem_tra NVARCHAR(200), ket_qua FLOAT, xu_ly NVARCHAR(200)"),
}

# Cột số được đối soát TỔNG giữa hai kho (ngoài số dòng của mọi bảng)
SUM_CHECKS = {"dw.FactDaily": "demand_rec", "ml.FactForecast": "lgbm_rec"}
SAI_SO = 1e-6  # sai số tương đối cho phép khi so tổng (cộng số thực theo thứ tự khác nhau lệch ~1e-12)


def kiem_tra_truoc_khi_xuat(con, select: str) -> list[tuple[str, str, int]]:
    """Đếm giá trị làm hỏng tệp CSV khi nạp bằng bcp: NaN/vô cực ở cột số,
    ký tự phân cách '|' hoặc xuống dòng ở cột chữ. Trả về [(cột, lỗi, số dòng)]."""
    rel = con.sql(select)
    checks = []
    for name, typ in zip(rel.columns, map(str, rel.types)):
        c = f'"{name}"'
        if typ in ("DOUBLE", "FLOAT"):
            checks.append((name, "NaN/vô cực", f"count(*) FILTER (WHERE isnan({c}) OR isinf({c}))"))
        elif typ == "VARCHAR":
            checks.append((name, "ký tự | hoặc xuống dòng",
                           f"count(*) FILTER (WHERE contains({c}, '|') OR contains({c}, chr(10)) OR contains({c}, chr(13)))"))
    if not checks:
        return []
    row = con.execute(f"SELECT {', '.join(q for *_, q in checks)} FROM ({select})").fetchone() or ()
    return [(name, loi, int(n)) for (name, loi, _), n in zip(checks, row) if n]


def lech_tuong_doi(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(a))


POST_SQL = f"""
USE {DB};
ALTER TABLE dw.DimSeries ADD CONSTRAINT FK_Series_Store FOREIGN KEY (store_id) REFERENCES dw.DimStore(store_id);
ALTER TABLE dw.DimSeries ADD CONSTRAINT FK_Series_Product FOREIGN KEY (product_id) REFERENCES dw.DimProduct(product_id);
ALTER TABLE dw.FactDaily ADD CONSTRAINT FK_Fact_Series FOREIGN KEY (series_id) REFERENCES dw.DimSeries(series_id);
ALTER TABLE dw.FactDaily ADD CONSTRAINT FK_Fact_Date FOREIGN KEY ([date]) REFERENCES dw.DimDate([date]);
CREATE CLUSTERED COLUMNSTORE INDEX CCI_FactDaily ON dw.FactDaily;
GO
CREATE OR ALTER VIEW bi.vw_FactDaily AS
SELECT f.*, s.store_id, s.product_id, st.city_id, p.first_category_id, p.second_category_id, p.third_category_id,
       s.velocity_group, s.sb_class, d.dow, d.is_weekend, d.is_holiday
FROM dw.FactDaily f JOIN dw.DimSeries s ON s.series_id = f.series_id
JOIN dw.DimStore st ON st.store_id = s.store_id JOIN dw.DimProduct p ON p.product_id = s.product_id
JOIN dw.DimDate d ON d.[date] = f.[date];
GO
CREATE OR ALTER VIEW bi.vw_StoreSummary AS
SELECT s.store_id, st.city_id, COUNT(*) AS so_dong, AVG(CAST(CASE WHEN f.so_hours > 0 THEN 1.0 ELSE 0 END AS FLOAT)) AS ty_le_ngay_het_hang,
       SUM(f.lost) / NULLIF(SUM(f.demand_rec), 0) AS ty_le_nhu_cau_bi_mat, SUM(f.demand_rec) AS tong_nhu_cau
FROM dw.FactDaily f JOIN dw.DimSeries s ON s.series_id = f.series_id JOIN dw.DimStore st ON st.store_id = s.store_id
WHERE f.split = 'train' GROUP BY s.store_id, st.city_id;
GO
CREATE OR ALTER VIEW bi.vw_Forecast AS
SELECT fc.*, s.store_id, s.product_id, p.first_category_id, s.velocity_group
FROM ml.FactForecast fc JOIN dw.DimSeries s ON s.series_id = fc.series_id JOIN dw.DimProduct p ON p.product_id = s.product_id;
GO
CREATE OR ALTER VIEW bi.vw_HourProfile AS SELECT * FROM dw.FactHourProfile;
GO
CREATE OR ALTER VIEW bi.vw_Metrics AS SELECT * FROM ml.Metrics;
GO
CREATE OR ALTER VIEW bi.vw_DQReport AS SELECT * FROM ml.DQReport;
GO
-- View dạng mô hình sao cho Power BI (Power BI chỉ đọc schema bi)
CREATE OR ALTER VIEW bi.DimStore AS SELECT store_id, city_id, so_san_pham FROM dw.DimStore;
GO
CREATE OR ALTER VIEW bi.DimProduct AS SELECT product_id, management_group_id, first_category_id, second_category_id, third_category_id FROM dw.DimProduct;
GO
CREATE OR ALTER VIEW bi.DimDate AS SELECT [date], split, dow, is_weekend, is_holiday FROM dw.DimDate;
GO
CREATE OR ALTER VIEW bi.DimSeries AS
SELECT series_id, store_id, product_id, mean_sale_train, stockout_day_rate_train, velocity_group, sb_class, it_du_lieu,
       CASE velocity_group WHEN 1 THEN N'Chậm nhất' WHEN 2 THEN N'Chậm' WHEN 3 THEN N'Khá' WHEN 4 THEN N'Nhanh nhất' END AS toc_do_ban,
       CASE sb_class WHEN 'deu' THEN N'Đều' WHEN 'that_thuong' THEN N'Thất thường'
                     WHEN 'gian_doan' THEN N'Gián đoạn' WHEN 'cuc_bo' THEN N'Cục bộ' ELSE sb_class END AS mau_nhu_cau,
       CASE sb_class WHEN 'deu' THEN 1 WHEN 'that_thuong' THEN 2 WHEN 'gian_doan' THEN 3 WHEN 'cuc_bo' THEN 4 ELSE 9 END AS mau_thu_tu
FROM dw.DimSeries;
GO
CREATE OR ALTER VIEW bi.FactDaily AS
SELECT series_id, [date], split, sale_obs, demand_rec, lost, so_hours, first_so_hour, discount_depth, activity_flag,
       rain_level, so_level, is_outlier, outlier_type FROM dw.FactDaily;
GO
CREATE OR ALTER VIEW bi.FactForecast AS
SELECT series_id, [date], sale_obs, demand_rec, so_hours, last7_raw, lgbm_raw, lgbm_rec, p50, p67, p80 FROM ml.FactForecast;
GO
-- so_quan_sat là trọng số: tỷ lệ theo giờ của nhiều ngành phải lấy trung bình có trọng số, không lấy AVG thường
CREATE OR ALTER VIEW bi.HourProfile AS
SELECT first_category_id, [hour], doanh_so_tb, ty_le_het_hang, so_quan_sat FROM dw.FactHourProfile;
GO
-- Chỉ lấy lần chạy chính thức: p3 mới nhất và p4 mới nhất trên TOÀN BỘ cửa hàng (bỏ các lần chạy thử 20/30 cửa hàng)
CREATE OR ALTER VIEW bi.Metrics AS
WITH chinh_thuc AS (
    SELECT r.run_id, ROW_NUMBER() OVER (PARTITION BY r.step ORDER BY r.finished_at DESC) AS rn
    FROM ml.ModelRun r
    -- bcp nạp params ở dạng CSV (bọc nháy ngoài, nháy trong bị nhân đôi) → bỏ nháy ngoài và nháy đôi trước khi đọc JSON
    CROSS APPLY (SELECT CASE WHEN LEFT(r.params, 1) = '"'
                             THEN REPLACE(SUBSTRING(r.params, 2, LEN(r.params) - 2), '""', '"')
                             ELSE r.params END AS js) p
    WHERE r.step = 'p3_khoi_phuc'
       OR (r.step = 'p4_train_kiem_dinh' AND JSON_VALUE(p.js, '$.stores') = 'all'))
SELECT m.run_id, m.thi_nghiem, m.phuong_phap, m.pham_vi, m.chi_so, m.gia_tri,
       CASE m.phuong_phap
           WHEN 'raw_censored' THEN N'Doanh số thô (bị che)'
           WHEN 'raw' THEN N'Doanh số thô (bị che)'
           WHEN 'profile' THEN N'Khôi phục theo tỷ trọng giờ'
           WHEN 'hybrid' THEN N'Khôi phục kết hợp (đề xuất)'
           WHEN 'last7_raw' THEN N'Trung bình 7 ngày (hiện tại)'
           WHEN 'snaive_raw' THEN N'Cùng thứ tuần trước'
           WHEN 'lgbm_raw' THEN N'LightGBM – doanh số thô'
           WHEN 'lgbm_l1' THEN N'LightGBM – không có dữ liệu hết hàng'
           WHEN 'lgbm_profile' THEN N'LightGBM – khôi phục tỷ trọng giờ'
           WHEN 'lgbm_rec' THEN N'LightGBM – khôi phục kết hợp (đề xuất)'
           WHEN 'a_trung_binh_7_ngay' THEN N'Nhập theo TB 7 ngày (hiện tại)'
           WHEN 'b_newsvendor_tho' THEN N'Newsvendor – doanh số thô'
           WHEN 'd_newsvendor_muc1' THEN N'Newsvendor – không có dữ liệu hết hàng'
           WHEN 'c_newsvendor_khoi_phuc' THEN N'Newsvendor – nhu cầu khôi phục (đề xuất)'
           ELSE m.phuong_phap END AS ten_phuong_phap
FROM ml.Metrics m JOIN chinh_thuc c ON c.run_id = m.run_id AND c.rn = 1;
GO
"""


def sql(server: str, query: str, db: str = "master") -> str:
    with tempfile.NamedTemporaryFile("w", suffix=".sql", delete=False, encoding="utf-8") as f:
        f.write(query)
        path = f.name
    r = subprocess.run(["sqlcmd", "-S", server, "-E", "-C", "-d", db, "-b", "-f", "65001", "-i", path, "-h", "-1", "-W"],
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stdout + r.stderr)
    return r.stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="localhost")
    ap.add_argument("--export-only", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    GOLD.mkdir(parents=True, exist_ok=True)

    con = connect()
    # ---- Chặn dữ liệu làm hỏng CSV TRƯỚC khi xuất bất kỳ bảng nào
    loi = [(table, *v) for table, (select, _) in TABLES.items() for v in kiem_tra_truoc_khi_xuat(con, select)]
    if loi:
        con.close()
        for table, cot, kieu, n in loi:
            print(f"  ✗ {table}.{cot}: {n:,} dòng có {kieu}")
        sys.exit("✗ Dừng Bước 6: dữ liệu có giá trị bcp không nạp đúng được – sửa ở bước tạo bảng (p2–p4) rồi chạy lại.")
    print(f"[{time.time()-t0:4.0f}s] Kiểm tra trước khi xuất: không có NaN/vô cực, ký tự '|' hay xuống dòng")

    counts, sums = {}, {}
    for table, (select, _) in TABLES.items():
        path = GOLD / f"{table}.csv"
        con.execute(f"COPY ({select}) TO '{path.as_posix()}' (HEADER false, DELIMITER '|', NULLSTR '')")
        counts[table] = scalar(con, f"SELECT count(*) FROM ({select})")
        if table in SUM_CHECKS:
            sums[table] = float(scalar(con, f'SELECT sum("{SUM_CHECKS[table]}") FROM ({select})'))
        print(f"[{time.time()-t0:4.0f}s] Xuất {table:20s} {counts[table]:>10,} dòng ({path.stat().st_size/1e6:.0f} MB)")
    con.close()
    if args.export_only:
        print("Đã xuất CSV, bỏ qua bước nạp SQL Server (--export-only).")
        return

    # ---- Tạo database, schema, bảng
    sql(args.server, f"IF DB_ID('{DB}') IS NULL CREATE DATABASE {DB};")
    ddl = [f"USE {DB};", "IF SCHEMA_ID('dw') IS NULL EXEC('CREATE SCHEMA dw');",
           "IF SCHEMA_ID('ml') IS NULL EXEC('CREATE SCHEMA ml');", "IF SCHEMA_ID('bi') IS NULL EXEC('CREATE SCHEMA bi');"]
    for v in ["bi.vw_FactDaily", "bi.vw_StoreSummary", "bi.vw_Forecast", "bi.vw_HourProfile", "bi.vw_Metrics", "bi.vw_DQReport"]:
        ddl.append(f"DROP VIEW IF EXISTS {v};")
    for t in ["dw.FactDaily", "ml.FactForecast", "dw.DimSeries", "dw.DimStore", "dw.DimProduct", "dw.DimDate",
              "dw.FactHourProfile", "ml.ModelRun", "ml.Metrics", "ml.DQReport"]:
        ddl.append(f"DROP TABLE IF EXISTS {t};")
    for table, (_, cols) in TABLES.items():
        ddl.append(f"CREATE TABLE {table} ({cols});")
    ddl.append("IF OBJECT_ID('ml.ReconcileLog') IS NULL CREATE TABLE ml.ReconcileLog (checked_at DATETIME2 DEFAULT SYSDATETIME(), "
               "bang NVARCHAR(40), dong_duckdb BIGINT, dong_sqlserver BIGINT, khop BIT);")
    # kho tạo từ phiên bản cũ chưa có cột đối soát tổng → bổ sung
    ddl.append("IF COL_LENGTH('ml.ReconcileLog', 'cot_tong') IS NULL ALTER TABLE ml.ReconcileLog "
               "ADD cot_tong NVARCHAR(40) NULL, tong_duckdb FLOAT NULL, tong_sqlserver FLOAT NULL;")
    sql(args.server, "\n".join(ddl))
    print(f"[{time.time()-t0:4.0f}s] Đã tạo database {DB} và các bảng")

    # ---- Nạp bằng bcp
    for table in TABLES:
        path = GOLD / f"{table}.csv"
        r = subprocess.run(["bcp", f"{DB}.{table}", "in", str(path), "-S", args.server, "-T", "-c", "-C", "65001",
                            "-t", "|", "-r", "0x0a", "-k", "-b", "200000"], capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            raise RuntimeError(r.stdout + r.stderr)
        print(f"[{time.time()-t0:4.0f}s] Nạp {table}")

    sql(args.server, POST_SQL, db=DB)
    print(f"[{time.time()-t0:4.0f}s] Đã tạo khóa ngoại, columnstore index, view bi.*")

    # ---- Đối soát
    def mot_gia_tri(q: str) -> str:
        return sql(args.server, f"SET NOCOUNT ON; {q}", db=DB).strip().splitlines()[-1].strip()

    ok_all = True
    for table, n in counts.items():
        m = int(mot_gia_tri(f"SELECT COUNT_BIG(*) FROM {table};"))
        ok = m == n
        cot, s_duck, s_sql = "NULL", "NULL", "NULL"
        if table in SUM_CHECKS:
            # kiểu 3 = đủ 17 chữ số, không làm tròn khi đổi sang chuỗi
            sv = float(mot_gia_tri(f"SELECT CONVERT(VARCHAR(40), SUM(CAST({SUM_CHECKS[table]} AS FLOAT)), 3) FROM {table};"))
            sd = sums[table]
            ok_tong = lech_tuong_doi(sd, sv) <= SAI_SO
            ok &= ok_tong
            cot, s_duck, s_sql = f"'{SUM_CHECKS[table]}'", repr(sd), repr(sv)
            print(f"  Đối soát tổng {table}.{SUM_CHECKS[table]:12s} DuckDB {sd:,.3f} | SQL Server {sv:,.3f} | "
                  f"lệch {lech_tuong_doi(sd, sv):.1e} | {'KHỚP' if ok_tong else 'LỆCH'}")
        ok_all &= ok
        sql(args.server, "INSERT INTO ml.ReconcileLog (bang, dong_duckdb, dong_sqlserver, khop, cot_tong, tong_duckdb, tong_sqlserver) "
                         f"VALUES ('{table}', {n}, {m}, {int(ok)}, {cot}, {s_duck}, {s_sql});", db=DB)
        print(f"  Đối soát {table:20s} DuckDB {n:>10,} | SQL Server {m:>10,} | {'KHỚP' if ok else 'LỆCH'}")
    if not ok_all:
        sys.exit(f"✗ Bước 6: có bảng lệch giữa DuckDB và SQL Server (xem ml.ReconcileLog) – {time.time()-t0:.0f}s")
    print(f"[{time.time()-t0:4.0f}s] XONG Bước 6 – mọi bảng khớp số dòng, tổng lệch ≤ {SAI_SO:g}")


if __name__ == "__main__":
    main()
