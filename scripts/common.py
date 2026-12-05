"""Hàm dùng chung cho các script: thêm src vào sys.path, nạp dữ liệu train/eval đã chuẩn bị."""
from __future__ import annotations

import json
import sys

# In được tiếng Việt khi chạy trong IDE / terminal không dùng UTF-8
import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from frn import clean, config, io, recovery  # noqa: E402
from frn.forecast import FUTURE_COLS, STATIC_COLS  # noqa: E402


def load_train_eval(source: str):
    """Trả về (meta_tr, H_tr, S_tr, meta_ev, H_ev, S_ev) đã làm sạch.

    source='sample': train lấy từ file mẫu 3 cửa hàng, eval lọc đúng các cửa hàng đó.
    source='full'  : toàn bộ train.parquet và eval.parquet.
    """
    if source == "sample":
        mt, Ht, St = io.load_sample_csv()
        stores = sorted(mt["store_id"].unique().tolist())
        me, He, Se = io.load_eval(stores=stores)
        keep = me.set_index(config.SERIES_KEYS).index.isin(mt.set_index(config.SERIES_KEYS).index)
        me, He, Se = me[keep].reset_index(drop=True), He[keep], Se[keep]
    elif source == "full":
        mt, Ht, St = io.load_train()
        me, He, Se = io.load_eval()
    else:
        raise ValueError(source)
    # dùng chung mã series cho train và eval
    key = mt.drop_duplicates(config.SERIES_KEYS)[config.SERIES_KEYS + ["series"]]
    me = me.drop(columns="series").merge(key, on=config.SERIES_KEYS, how="left")
    if me["series"].isna().any():
        raise ValueError("Eval có chuỗi không xuất hiện trong train")
    me["series"] = me["series"].astype(np.int32)
    return clean.prepare(mt, St), Ht, St, clean.prepare(me, Se), He, Se


def group_of_series(meta: pd.DataFrame) -> np.ndarray:
    """Ngành cấp 3 của từng chuỗi (dùng để co tỷ trọng giờ)."""
    return meta.drop_duplicates("series").sort_values("series")["third_category_id"].to_numpy()


def fit_recovery(meta: pd.DataFrame, H: np.ndarray, S: np.ndarray, method: str = "hybrid") -> recovery.RecoveryModel:
    """Học tham số khôi phục trên toàn bộ dữ liệu được truyền vào (chỉ truyền train)."""
    return recovery.fit_model(H, S, meta["series"].to_numpy(), meta["dt"].dt.dayofweek.to_numpy(),
                              group_of_series(meta), method=method)


def apply_recovery(meta: pd.DataFrame, H: np.ndarray, S: np.ndarray, model: recovery.RecoveryModel) -> np.ndarray:
    return recovery.apply_model(H, S, meta["series"].to_numpy(), meta["dt"].dt.dayofweek.to_numpy(), model)


def daily_table(meta: pd.DataFrame, H: np.ndarray, S: np.ndarray, D: np.ndarray) -> pd.DataFrame:
    out = recovery.recovered_daily(meta, H, S, D)
    out["stockout_ratio"] = out["so_hours"] / config.N_BUSINESS_HOURS
    for c in FUTURE_COLS + STATIC_COLS:
        out[c] = meta[c].to_numpy()
    return out


def save_json(obj, name: str):
    config.RESULTS_DIR.mkdir(exist_ok=True)
    path = config.RESULTS_DIR / name
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    return path


if __name__ == "__main__":  # bấm Run trực tiếp: module dùng chung, chỉ kiểm tra dữ liệu đầu vào
    print("common.py: hàm dùng chung cho các script nghiên cứu trong scripts/ (không có gì để chạy riêng).")
    for _f in (config.SAMPLE_CSV, config.TRAIN_PARQUET, config.EVAL_PARQUET):
        print(f"  {'✓' if _f.exists() else '✗ thiếu'} {_f.relative_to(ROOT)}")
    print("  → Ví dụ: python scripts/run_recovery.py   |   toàn bộ quy trình: python run_all.py")
