"""Hàm dùng chung cho các bước của pipeline: kết nối kho, mã lần chạy, ghi nhật ký và chỉ số."""
import sys

# In được tiếng Việt khi chạy trong IDE / terminal không dùng UTF-8
import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")
import json
import uuid
from datetime import datetime
from pathlib import Path

import duckdb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "warehouse" / "freshretail.duckdb"


def open_db(path: Path = DB_PATH):
    """Mở kho DuckDB; nếu kho đang bị chương trình khác giữ thì báo lỗi dễ hiểu."""
    try:
        return duckdb.connect(str(path))
    except duckdb.IOException as e:
        if "being used by another process" in str(e) or "already open" in str(e):
            pid = str(e).split("PID")[-1].strip(" )\n") if "PID" in str(e) else "?"
            raise SystemExit(
                "\n✗ Kho DuckDB đang được một chương trình Python khác mở (PID "
                f"{pid}).\n  DuckDB chỉ cho MỘT chương trình ghi vào kho cùng lúc.\n"
                "  Thường gặp: web app Streamlit (app/app.py) đang mở, run_all.py / bước khác đang chạy ở terminal khác,\n"
                "  hoặc notebook còn giữ kết nối.\n"
                "  → Dừng chương trình đó (Ctrl+C trong terminal của nó, hoặc Task Manager → PID trên), rồi chạy lại.")
        raise


def scalar(con, sql: str, params=None):
    """Chạy câu truy vấn trả về MỘT giá trị; báo lỗi rõ nếu không có dòng nào."""
    row = con.execute(sql, params or []).fetchone()
    if row is None:
        raise RuntimeError(f"Truy vấn không trả về dòng nào: {sql[:80]}")
    return row[0]


def connect():
    con = open_db()
    con.execute("CREATE SCHEMA IF NOT EXISTS ml")
    con.execute("""CREATE TABLE IF NOT EXISTS ml.run_log (
        run_id VARCHAR, step VARCHAR, finished_at TIMESTAMP, seconds DOUBLE, params VARCHAR)""")
    con.execute("""CREATE TABLE IF NOT EXISTS ml.metrics (
        run_id VARCHAR, thi_nghiem VARCHAR, phuong_phap VARCHAR, pham_vi VARCHAR, chi_so VARCHAR, gia_tri DOUBLE)""")
    return con


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]


def log_run(con, run_id: str, step: str, seconds: float, params: dict):
    con.execute("INSERT INTO ml.run_log VALUES (?, ?, now(), ?, ?)",
                [run_id, step, round(seconds, 1), json.dumps(params, ensure_ascii=False, default=str)])


def save_metrics(con, run_id: str, rows):
    """rows: danh sách (thi_nghiem, phuong_phap, pham_vi, chi_so, gia_tri)."""
    con.executemany("INSERT INTO ml.metrics VALUES (?, ?, ?, ?, ?, ?)",
                    [(run_id, *r[:4], float(r[4])) for r in rows])


def to_numpy_lists(con, sql: str, dtype) -> np.ndarray:
    """Đọc một cột mảng (24 phần tử) thành ma trận numpy (n, 24)."""
    rel = con.sql(sql)
    res = rel.fetch_arrow_table() if hasattr(rel, "fetch_arrow_table") else rel.arrow()
    if hasattr(res, "read_all"):
        res = res.read_all()
    col = res.column(0).combine_chunks()
    return col.flatten().to_numpy(zero_copy_only=False).astype(dtype).reshape(-1, 24)


if __name__ == "__main__":  # bấm Run trực tiếp: đây là module dùng chung, in tình trạng kho thay vì im lặng
    print(f"kho.py: hàm dùng chung cho các bước pipeline. Kho DuckDB: {DB_PATH}")
    if DB_PATH.exists():
        with open_db() as _con:
            print(f"  ✓ Mở được kho ({DB_PATH.stat().st_size / 1e6:,.0f} MB), "
                  f"{scalar(_con, 'SELECT count(*) FROM ml.run_log')} lượt chạy đã ghi trong ml.run_log")
    else:
        print("  ✗ Chưa có kho – chạy: python run_all.py")
    print("  → Chạy toàn bộ quy trình: python run_all.py")
