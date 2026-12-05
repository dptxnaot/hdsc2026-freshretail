"""Chạy TOÀN BỘ quy trình theo đúng thứ tự, dừng ngay khi một bước lỗi.

    Bước 2  pipeline/p1_nap_kho.py          nạp dữ liệu gốc vào kho DuckDB (bronze)
    Bước 3  pipeline/p2_tien_xu_ly.py       tiền xử lý 5 nhóm trong kho (silver)
    Bước 4  pipeline/p3_khoi_phuc.py        khôi phục nhu cầu bị che
    Bước 5  pipeline/p4_train_kiem_dinh.py  train + kiểm định (khoảng 7 phút)
    Bước 6  pipeline/p5_day_sqlserver.py    đẩy sang SQL Server (bỏ qua nếu SQL Server chưa chạy)
    Bước 7  powerbi/tao_pbip.py             sinh dự án Power BI

Chạy trong terminal hoặc bấm Run trên file này trong IDE:
    python run_all.py               # toàn bộ
    python run_all.py --tu 4        # chạy từ bước 4 trở đi
    python run_all.py --den 4       # chỉ chạy đến bước 4
    python run_all.py --nhanh       # bước 5 chỉ chạy thử trên 30 cửa hàng

Các file trong src/frn/ là thư viện, KHÔNG chạy trực tiếp.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent
STEPS = [
    (2, "Nạp dữ liệu vào kho DuckDB", ["pipeline/p1_nap_kho.py"]),
    (3, "Tiền xử lý 5 nhóm trong kho", ["pipeline/p2_tien_xu_ly.py"]),
    (4, "Khôi phục nhu cầu", ["pipeline/p3_khoi_phuc.py"]),
    (5, "Train và kiểm định", ["pipeline/p4_train_kiem_dinh.py"]),
    (6, "Đẩy sang SQL Server", ["pipeline/p5_day_sqlserver.py"]),
    (7, "Sinh dự án Power BI", ["powerbi/tao_pbip.py"]),
]


def sqlserver_running() -> bool:
    if not shutil.which("sqlcmd"):
        return False
    r = subprocess.run(["sqlcmd", "-S", "localhost", "-E", "-C", "-l", "5", "-Q", "SELECT 1"],
                       capture_output=True, text=True)
    return r.returncode == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tu", type=int, default=2, help="bắt đầu từ bước số")
    ap.add_argument("--den", type=int, default=7, help="dừng sau bước số")
    ap.add_argument("--nhanh", action="store_true", help="bước 5 chỉ chạy trên 30 cửa hàng")
    args = ap.parse_args()

    missing = [p for p in ("data/train.parquet", "data/eval.parquet") if not (ROOT / p).exists()]
    if missing:
        raise SystemExit(f"Thiếu dữ liệu: {missing}. Tải từ Hugging Face Dingdong-Inc/FreshRetailNet-50K vào thư mục data/")

    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    t0 = time.time()
    for no, name, cmd in STEPS:
        if not (args.tu <= no <= args.den):
            continue
        cmd = list(cmd)
        if no == 5 and args.nhanh:
            cmd += ["--stores", "30"]
        if no == 6 and not sqlserver_running():
            print(f"\n=== Bước {no}: {name} → BỎ QUA (SQL Server chưa chạy: mở PowerShell quyền Admin, gõ Start-Service MSSQLSERVER)")
            continue
        if no == 7 and not (ROOT / "powerbi" / "FreshRetail.pbix").exists():
            print(f"\n=== Bước {no}: {name} → BỎ QUA (cần file powerbi/FreshRetail.pbix do Power BI lưu ra)")
            continue
        print(f"\n=== Bước {no}: {name}  ({' '.join(cmd)})", flush=True)
        t1 = time.time()
        r = subprocess.run([sys.executable, *[str(ROOT / cmd[0])], *cmd[1:]], cwd=ROOT, env=env)
        if r.returncode != 0:
            raise SystemExit(f"\n✗ Bước {no} lỗi (mã {r.returncode}). Sửa lỗi rồi chạy lại: python run_all.py --tu {no}")
        print(f"✓ Bước {no} xong sau {time.time() - t1:.0f} giây", flush=True)
    print(f"\nHOÀN TẤT sau {(time.time() - t0) / 60:.1f} phút. Kết quả: warehouse/, results/, SQL Server FreshRetailDW, powerbi/")


if __name__ == "__main__":
    main()
