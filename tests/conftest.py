import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

if __name__ == "__main__":  # bấm Run trực tiếp: file này chỉ để pytest tự nạp, in hướng dẫn thay vì im lặng
    import io

    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("conftest.py được pytest tự nạp khi kiểm thử, chạy riêng không làm gì.")
    print("  → Chạy kiểm thử: python -m pytest tests   (hoặc bấm Run trên tests/test_core.py)")
