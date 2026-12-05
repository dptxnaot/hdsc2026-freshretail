"""BƯỚC 2 – Nạp toàn bộ dữ liệu gốc vào kho DuckDB (lớp BRONZE).

- Kho: warehouse/freshretail.duckdb (một file, chạy lại được trên mọi máy).
- bronze.sales: train + eval GIỮ NGUYÊN mọi cột gốc, chỉ thêm:
      split       : 'train' / 'eval'
      _source     : tên file gốc
      _loaded_at  : thời điểm nạp
- meta.load_log: nhật ký mỗi lần nạp (số dòng nguồn, số dòng đã nạp, dung lượng, SHA-256 của file).
- Đối soát: số dòng trong kho phải bằng số dòng trong file Parquet, nếu lệch thì dừng.

Chạy:
    python pipeline/p1_nap_kho.py
"""
import sys

# In được tiếng Việt khi chạy trong IDE / terminal không dùng UTF-8
import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")
import hashlib
import time
import uuid
from datetime import datetime
from pathlib import Path

import duckdb

from kho import open_db, scalar

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WAREHOUSE = ROOT / "warehouse"
DB_PATH = WAREHOUSE / "freshretail.duckdb"
SOURCES = {"train": DATA / "train.parquet", "eval": DATA / "eval.parquet"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    t0 = time.time()
    WAREHOUSE.mkdir(exist_ok=True)
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    con = open_db(DB_PATH)
    con.execute("CREATE SCHEMA IF NOT EXISTS bronze")
    con.execute("CREATE SCHEMA IF NOT EXISTS meta")
    con.execute("""
        CREATE TABLE IF NOT EXISTS meta.load_log (
            run_id VARCHAR, split VARCHAR, source VARCHAR, rows_source BIGINT, rows_loaded BIGINT,
            file_bytes BIGINT, sha256 VARCHAR, loaded_at TIMESTAMP, seconds DOUBLE, status VARCHAR)""")

    # Nạp lại từ đầu mỗi lần chạy để kho luôn khớp với file gốc
    con.execute("DROP TABLE IF EXISTS bronze.sales")
    first = True
    for split, path in SOURCES.items():
        if not path.exists():
            raise FileNotFoundError(f"Không thấy {path}. Tải từ Hugging Face Dingdong-Inc/FreshRetailNet-50K")
        t1 = time.time()
        rows_source = scalar(con, f"SELECT sum(num_rows) FROM parquet_file_metadata('{path.as_posix()}')")
        select = (f"SELECT *, '{split}' AS split, '{path.name}' AS _source, now()::TIMESTAMP AS _loaded_at "
                  f"FROM read_parquet('{path.as_posix()}')")
        if first:
            con.execute(f"CREATE TABLE bronze.sales AS {select}")
            first = False
        else:
            con.execute(f"INSERT INTO bronze.sales BY NAME {select}")
        rows_loaded = scalar(con, "SELECT count(*) FROM bronze.sales WHERE split = ?", [split])
        status = "OK" if rows_loaded == rows_source else "LECH_SO_DONG"
        con.execute("INSERT INTO meta.load_log VALUES (?, ?, ?, ?, ?, ?, ?, now(), ?, ?)",
                    [run_id, split, path.name, rows_source, rows_loaded, path.stat().st_size, sha256(path),
                     round(time.time() - t1, 1), status])
        print(f"  {split:5s}: nguồn {rows_source:,} dòng → kho {rows_loaded:,} dòng [{status}] ({time.time()-t1:.0f}s)")
        if status != "OK":
            raise SystemExit(f"Đối soát thất bại cho {split}")

    print("\nTóm tắt lớp BRONZE:")
    print(con.execute("""
        SELECT split, count(*) AS so_dong, count(DISTINCT (store_id, product_id)) AS so_chuoi,
               count(DISTINCT store_id) AS cua_hang, count(DISTINCT product_id) AS san_pham,
               min(dt) AS tu_ngay, max(dt) AS den_ngay
        FROM bronze.sales GROUP BY split ORDER BY split DESC""").df().to_string(index=False))
    print("\nCột và kiểu dữ liệu:")
    print(con.execute("DESCRIBE bronze.sales").df()[["column_name", "column_type"]].to_string(index=False))
    con.close()
    print(f"\nKho: {DB_PATH.relative_to(ROOT)} ({DB_PATH.stat().st_size/1e6:.0f} MB) · run_id {run_id} · {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
