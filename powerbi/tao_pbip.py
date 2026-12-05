"""Sinh dự án Power BI (FreshRetail.pbip) đọc từ kho SQL Server FreshRetailDW, schema bi.

- FreshRetail.SemanticModel : mô hình sao (TMDL), quan hệ, measure DAX, tham số Server/Database
- FreshRetail.Report        : 4 trang báo cáo (định dạng PBIR)
Theme và phiên bản schema lấy từ file FreshRetail.pbix do Power BI trên máy lưu ra.

Chạy:  python powerbi/tao_pbip.py     → mở powerbi/FreshRetail.pbip bằng Power BI Desktop, bấm Refresh.
"""
import sys

# In được tiếng Việt khi chạy trong IDE / terminal không dùng UTF-8
import io as _io

for _s in (sys.stdout, sys.stderr):
    if isinstance(_s, _io.TextIOWrapper):  # chỉ TextIOWrapper mới có reconfigure
        _s.reconfigure(encoding="utf-8", errors="replace")
import json
from typing import Any
import shutil
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
NAME = "FreshRetail"
SM = HERE / f"{NAME}.SemanticModel"
RP = HERE / f"{NAME}.Report"
PBIX = HERE / f"{NAME}.pbix"
VISUAL_SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/visualContainer/2.4.0/schema.json"
PAGE_SCHEMA = "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/page/2.1.0/schema.json"
T = "\t"


def write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def wjson(path: Path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2))


# =====================================================================================
# 1. MÔ HÌNH DỮ LIỆU (TMDL)
# =====================================================================================
# bảng -> (view nguồn, [(cột, kiểu, summarizeBy, formatString)])
TABLES = {
    "DimStore": ("DimStore", [("store_id", "int64", "none", None), ("city_id", "int64", "none", None),
                              ("so_san_pham", "int64", "none", None)]),
    "DimProduct": ("DimProduct", [("product_id", "int64", "none", None), ("management_group_id", "int64", "none", None),
                                  ("first_category_id", "int64", "none", None), ("second_category_id", "int64", "none", None),
                                  ("third_category_id", "int64", "none", None)]),
    "DimDate": ("DimDate", [("date", "dateTime", "none", "dd/MM/yyyy"), ("split", "string", "none", None),
                            ("dow", "int64", "none", None), ("is_weekend", "int64", "none", None),
                            ("is_holiday", "int64", "none", None)]),
    "DimSeries": ("DimSeries", [("series_id", "int64", "none", None), ("store_id", "int64", "none", None),
                                ("product_id", "int64", "none", None), ("mean_sale_train", "double", "none", "0.00"),
                                ("stockout_day_rate_train", "double", "none", "0.0%"), ("velocity_group", "int64", "none", None),
                                ("sb_class", "string", "none", None), ("it_du_lieu", "int64", "none", None),
                                ("toc_do_ban", "string", "none", None), ("mau_nhu_cau", "string", "none", None),
                                ("mau_thu_tu", "int64", "none", None)]),
    "FactDaily": ("FactDaily", [("series_id", "int64", "none", None), ("date", "dateTime", "none", "dd/MM/yyyy"),
                                ("split", "string", "none", None), ("sale_obs", "double", "sum", "#,0.0"),
                                ("demand_rec", "double", "sum", "#,0.0"), ("lost", "double", "sum", "#,0.0"),
                                ("so_hours", "int64", "none", None), ("first_so_hour", "int64", "none", None),
                                ("discount_depth", "double", "none", "0%"), ("activity_flag", "int64", "none", None),
                                ("rain_level", "string", "none", None), ("so_level", "string", "none", None),
                                ("is_outlier", "int64", "none", None), ("outlier_type", "string", "none", None)]),
    "FactForecast": ("FactForecast", [("series_id", "int64", "none", None), ("date", "dateTime", "none", "dd/MM/yyyy"),
                                      ("sale_obs", "double", "sum", "#,0.0"), ("demand_rec", "double", "sum", "#,0.0"),
                                      ("so_hours", "int64", "none", None), ("last7_raw", "double", "sum", "#,0.0"),
                                      ("lgbm_raw", "double", "sum", "#,0.0"), ("lgbm_rec", "double", "sum", "#,0.0"),
                                      ("p50", "double", "sum", "#,0.0"), ("p67", "double", "sum", "#,0.0"),
                                      ("p80", "double", "sum", "#,0.0")]),
    "HourProfile": ("HourProfile", [("first_category_id", "int64", "none", None), ("hour", "int64", "none", None),
                                    ("doanh_so_tb", "double", "none", "0.000"), ("ty_le_het_hang", "double", "none", "0.0%"),
                                    ("so_quan_sat", "int64", "none", "#,0")]),
    "Metrics": ("Metrics", [("run_id", "string", "none", None), ("thi_nghiem", "string", "none", None),
                            ("phuong_phap", "string", "none", None), ("pham_vi", "string", "none", None),
                            ("chi_so", "string", "none", None), ("gia_tri", "double", "none", "0.0000"),
                            ("ten_phuong_phap", "string", "none", None)]),
    "DQReport": ("vw_DQReport", [("stt", "int64", "none", None), ("kiem_tra", "string", "none", None),
                                 ("ket_qua", "double", "none", "#,0.0"), ("xu_ly", "string", "none", None)]),
}

INSTOCK = "FILTER(FactForecast, FactForecast[so_hours] = 0)"
E1_DE_XUAT = "Khôi phục kết hợp (đề xuất)"


def _mt(bo_loc: str, e6: bool = False) -> str:
    """Đọc 1 số từ ml.Metrics; BLANK nếu ngữ cảnh chứa nhiều phương pháp."""
    pv = 'VAR pv = "Co:Cu=" & [Tỷ lệ đang chọn]\n' if e6 else ""
    return f"{pv}RETURN IF(HASONEVALUE(Metrics[ten_phuong_phap]), CALCULATE(MAX(Metrics[gia_tri]), {bo_loc}))" if e6 else \
        f"IF(HASONEVALUE(Metrics[ten_phuong_phap]), CALCULATE(MAX(Metrics[gia_tri]), {bo_loc}))"
MEASURES = {
    "FactDaily": [
        ("Doanh số quan sát", 'CALCULATE(SUM(FactDaily[sale_obs]), FactDaily[split] = "train")', "#,0"),
        ("Nhu cầu khôi phục", 'CALCULATE(SUM(FactDaily[demand_rec]), FactDaily[split] = "train")', "#,0"),
        ("Nhu cầu bị mất", 'CALCULATE(SUM(FactDaily[lost]), FactDaily[split] = "train")', "#,0"),
        ("Tỷ lệ nhu cầu bị mất", "DIVIDE([Nhu cầu bị mất], [Nhu cầu khôi phục])", "0.0%"),
        ("Tỷ lệ ngày hết hàng",
         'DIVIDE(CALCULATE(COUNTROWS(FactDaily), FactDaily[split] = "train", FactDaily[so_hours] > 0), '
         'CALCULATE(COUNTROWS(FactDaily), FactDaily[split] = "train"))', "0.0%"),
        ("Số chuỗi", "DISTINCTCOUNT(FactDaily[series_id])", "#,0"),
        ("Tỷ lệ ngày ngoại lai",
         'DIVIDE(CALCULATE(COUNTROWS(FactDaily), FactDaily[split] = "train", FactDaily[is_outlier] = 1), '
         'CALCULATE(COUNTROWS(FactDaily), FactDaily[split] = "train", FactDaily[so_hours] = 0))', "0.0%"),
    ],
    "HourProfile": [
        # Trung bình CÓ TRỌNG SỐ theo số quan sát (AVERAGE thường coi ngành nhỏ nặng ngang ngành lớn → sai 21h: 37% thay vì 41%)
        ("Tỷ lệ hết hàng theo giờ",
         "CALCULATE(DIVIDE(SUMX(HourProfile, HourProfile[ty_le_het_hang] * HourProfile[so_quan_sat]), SUM(HourProfile[so_quan_sat])), "
         "KEEPFILTERS(HourProfile[hour] >= 6 && HourProfile[hour] <= 21))", "0.0%"),
        ("Doanh số TB theo giờ",
         "DIVIDE(SUMX(HourProfile, HourProfile[doanh_so_tb] * HourProfile[so_quan_sat]), SUM(HourProfile[so_quan_sat]))", "0.000"),
    ],
    "FactForecast": [
        ("Nhu cầu thực tế (eval đủ hàng)", "CALCULATE(SUM(FactForecast[sale_obs]), FactForecast[so_hours] = 0)", "#,0"),
        ("Doanh số thực tế", "SUM(FactForecast[sale_obs])", "#,0.0"),
        # So sánh dự báo/lượng nhập với thực tế CHỈ trên ngày đủ hàng (ngày hết hàng thì doanh số < nhu cầu thật)
        ("Dự báo khôi phục (ngày đủ hàng)", "CALCULATE(SUM(FactForecast[lgbm_rec]), FactForecast[so_hours] = 0)", "#,0"),
        ("Dự báo thô (ngày đủ hàng)", "CALCULATE(SUM(FactForecast[lgbm_raw]), FactForecast[so_hours] = 0)", "#,0"),
        ("TB 7 ngày (ngày đủ hàng)", "CALCULATE(SUM(FactForecast[last7_raw]), FactForecast[so_hours] = 0)", "#,0"),
        ("Nhập đề xuất (ngày đủ hàng)", "CALCULATE([Lượng nhập đề xuất], FactForecast[so_hours] = 0)", "#,0"),
        ("Tình trạng", 'IF(COUNTROWS(FactForecast) = 1, IF(MAX(FactForecast[so_hours]) > 0, "Hết hàng – bán bị che", "Đủ hàng"))', None),
        ("Dự báo LightGBM khôi phục", "SUM(FactForecast[lgbm_rec])", "#,0"),
        ("Dự báo LightGBM thô", "SUM(FactForecast[lgbm_raw])", "#,0"),
        ("Nhập theo TB 7 ngày", "SUM(FactForecast[last7_raw])", "#,0"),
        ("WAPE TB 7 ngày", f"DIVIDE(SUMX({INSTOCK}, ABS(FactForecast[last7_raw] - FactForecast[sale_obs])), [Nhu cầu thực tế (eval đủ hàng)])", "0.0%"),
        ("WAPE LightGBM thô", f"DIVIDE(SUMX({INSTOCK}, ABS(FactForecast[lgbm_raw] - FactForecast[sale_obs])), [Nhu cầu thực tế (eval đủ hàng)])", "0.0%"),
        ("WAPE LightGBM khôi phục", f"DIVIDE(SUMX({INSTOCK}, ABS(FactForecast[lgbm_rec] - FactForecast[sale_obs])), [Nhu cầu thực tế (eval đủ hàng)])", "0.0%"),
        ("WPE LightGBM thô", f"DIVIDE(SUMX({INSTOCK}, FactForecast[lgbm_raw] - FactForecast[sale_obs]), [Nhu cầu thực tế (eval đủ hàng)])", "+0.0%;-0.0%"),
        ("WPE LightGBM khôi phục", f"DIVIDE(SUMX({INSTOCK}, FactForecast[lgbm_rec] - FactForecast[sale_obs]), [Nhu cầu thực tế (eval đủ hàng)])", "+0.0%;-0.0%"),
        ("Lượng nhập đề xuất",
         "SWITCH([Cu đã chọn], 1, SUM(FactForecast[p50]), 2, SUM(FactForecast[p67]), SUM(FactForecast[p80]))", "#,0"),
        ("Chi phí đề xuất", f"""VAR cu = [Cu đã chọn]
RETURN SUMX({INSTOCK},
    VAR q = SWITCH(cu, 1, FactForecast[p50], 2, FactForecast[p67], FactForecast[p80])
    RETURN cu * MAX(FactForecast[sale_obs] - q, 0) + MAX(q - FactForecast[sale_obs], 0))""", "#,0"),
        ("Chi phí cách hiện tại", f"""VAR cu = [Cu đã chọn]
RETURN SUMX({INSTOCK},
    VAR q = FactForecast[last7_raw]
    RETURN cu * MAX(FactForecast[sale_obs] - q, 0) + MAX(q - FactForecast[sale_obs], 0))""", "#,0"),
        ("Chi phí so với cách hiện tại", "DIVIDE([Chi phí đề xuất], [Chi phí cách hiện tại])", "0.00"),
        ("Chi phí giảm so với hiện tại", "1 - [Chi phí so với cách hiện tại]", "0.0%"),
        ("Tỷ lệ đáp ứng (đề xuất)", f"""VAR cu = [Cu đã chọn]
RETURN DIVIDE(SUMX({INSTOCK},
    VAR q = SWITCH(cu, 1, FactForecast[p50], 2, FactForecast[p67], FactForecast[p80])
    RETURN MIN(q, FactForecast[sale_obs])), [Nhu cầu thực tế (eval đủ hàng)])""", "0.0%"),
        ("Tỷ lệ đáp ứng (hiện tại)",
         f"DIVIDE(SUMX({INSTOCK}, MIN(FactForecast[last7_raw], FactForecast[sale_obs])), [Nhu cầu thực tế (eval đủ hàng)])", "0.0%"),
    ],
    "TyLeChiPhi": [("Cu đã chọn", "SELECTEDVALUE(TyLeChiPhi[Cu], 4)", "0"),
                   ("Tỷ lệ đang chọn", 'SELECTEDVALUE(TyLeChiPhi[Co:Cu], "1:4")', None)],
    # Số CHÍNH THỨC do pipeline ghi vào ml.Metrics – đặt cạnh số DAX tính lại để đối chiếu
    # Mỗi số chỉ có nghĩa với ĐÚNG MỘT phương pháp → nếu ngữ cảnh gồm nhiều phương pháp (dòng tổng, thẻ) thì trả BLANK
    # thay vì MAX (MAX sẽ lặng lẽ trả số của phương pháp tệ nhất).
    "Metrics": [
        ("WAPE (kiểm định)", _mt('Metrics[thi_nghiem] = "E2_du_bao", Metrics[chi_so] = "WAPE"'), "0.0%"),
        ("WPE (kiểm định)", _mt('Metrics[thi_nghiem] = "E2_du_bao", Metrics[chi_so] = "WPE"'), "+0.0%;-0.0%"),
        ("WAPE giờ bị che (E1)", _mt('Metrics[thi_nghiem] = "E1_khoi_phuc", Metrics[chi_so] = "WAPE", Metrics[pham_vi] = "gio_bi_che"'), "0.0%"),
        ("WAPE cả ngày (E1)", _mt('Metrics[thi_nghiem] = "E1_khoi_phuc", Metrics[chi_so] = "WAPE", Metrics[pham_vi] = "ca_ngay"'), "0.0%"),
        ("WPE cả ngày (E1)", _mt('Metrics[thi_nghiem] = "E1_khoi_phuc", Metrics[chi_so] = "WPE", Metrics[pham_vi] = "ca_ngay"'), "+0.0%;-0.0%"),
        ("Chi phí so với TB 7 ngày (kiểm định)",
         _mt('Metrics[thi_nghiem] = "E6_newsvendor", Metrics[chi_so] = "chi_phi_so_voi_a", Metrics[pham_vi] = pv', e6=True), "0.00"),
        ("Đáp ứng nhu cầu (kiểm định)",
         _mt('Metrics[thi_nghiem] = "E6_newsvendor", Metrics[chi_so] = "ty_le_dap_ung", Metrics[pham_vi] = pv', e6=True), "0.0%"),
        # Thẻ trang 4: chỉ định rõ phương pháp đề xuất (khôi phục kết hợp)
        ("E1 WAPE giờ bị che – đề xuất", f'CALCULATE([WAPE giờ bị che (E1)], Metrics[ten_phuong_phap] = "{E1_DE_XUAT}")', "0.0%"),
        ("E1 WAPE cả ngày – đề xuất", f'CALCULATE([WAPE cả ngày (E1)], Metrics[ten_phuong_phap] = "{E1_DE_XUAT}")', "0.0%"),
        ("E1 WPE cả ngày – đề xuất", f'CALCULATE([WPE cả ngày (E1)], Metrics[ten_phuong_phap] = "{E1_DE_XUAT}")', "+0.0%;-0.0%"),
    ],
}
RELATIONSHIPS = [
    ("FactDaily", "series_id", "DimSeries", "series_id"),
    ("FactDaily", "date", "DimDate", "date"),
    ("FactForecast", "series_id", "DimSeries", "series_id"),
    ("FactForecast", "date", "DimDate", "date"),
    ("DimSeries", "store_id", "DimStore", "store_id"),
    ("DimSeries", "product_id", "DimProduct", "product_id"),
]


def q(name: str) -> str:
    return name if name.replace("_", "").isalnum() and name.isascii() else f"'{name}'"


def measure_tmdl(name, expr, fmt) -> str:
    if "\n" in expr:
        body = "\n".join(T * 3 + line for line in expr.splitlines())
        s = f"{T}measure {q(name)} = ```\n{body}\n{T*3}```\n"
    else:
        s = f"{T}measure {q(name)} = {expr}\n"
    return s + (f"{T*2}formatString: {fmt}\n\n" if fmt else "\n")


SORT_BY = {("DimSeries", "toc_do_ban"): "velocity_group", ("DimSeries", "mau_nhu_cau"): "mau_thu_tu"}


def table_tmdl(table, view, cols) -> str:
    s = f"table {table}\n\n"
    for m in MEASURES.get(table, []):
        s += measure_tmdl(*m)
    for col, dtype, summ, fmt in cols:
        s += f"{T}column {q(col)}\n{T*2}dataType: {dtype}\n"
        if fmt:
            s += f"{T*2}formatString: {fmt}\n"
        if (table, col) in SORT_BY:
            s += f"{T*2}sortByColumn: {SORT_BY[(table, col)]}\n"
        s += f"{T*2}summarizeBy: {summ}\n{T*2}sourceColumn: {col}\n\n"
    s += (f"{T}partition {table} = m\n{T*2}mode: import\n{T*2}source =\n"
          f"{T*4}let\n{T*5}Source = Sql.Database(Server, Database),\n"
          f"{T*5}Data = Source{{[Schema=\"bi\",Item=\"{view}\"]}}[Data]\n{T*4}in\n{T*5}Data\n\n")
    return s


def build_semantic_model():
    # Chỉ xóa phần định nghĩa; GIỮ thư mục .pbi (cache.abf = dữ liệu đã Refresh) để mở lại không phải nạp lại
    shutil.rmtree(SM / "definition", ignore_errors=True)
    wjson(SM / "definition.pbism", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/semanticModel/definitionProperties/1.0.0/schema.json",
        "version": "4.0", "settings": {}})
    write(SM / "definition" / "database.tmdl", "database\n\tcompatibilityLevel: 1600\n\n")
    model = ("model Model\n\tculture: vi-VN\n\tdefaultPowerBIDataSourceVersion: powerBI_V3\n\tsourceQueryCulture: en-US\n"
             "\tdataAccessOptions\n\t\tlegacyRedirects\n\t\treturnErrorValuesAsNull\n\n")
    for t in list(TABLES) + ["TyLeChiPhi"]:
        model += f"ref table {t}\n"
    write(SM / "definition" / "model.tmdl", model + "\n")
    write(SM / "definition" / "expressions.tmdl",
          'expression Server = "localhost" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
          "\tannotation PBI_ResultType = Text\n\n"
          'expression Database = "FreshRetailDW" meta [IsParameterQuery=true, Type="Text", IsParameterQueryRequired=true]\n'
          "\tannotation PBI_ResultType = Text\n\n")
    for table, (view, cols) in TABLES.items():
        write(SM / "definition" / "tables" / f"{table}.tmdl", table_tmdl(table, view, cols))
    calc = "table TyLeChiPhi\n\n"
    for m in MEASURES["TyLeChiPhi"]:
        calc += measure_tmdl(*m)
    calc += ("\tcolumn 'Co:Cu'\n\t\tdataType: string\n\t\tisNameInferred\n\t\tsummarizeBy: none\n\t\tsourceColumn: [Co:Cu]\n"
             "\t\tsortByColumn: Cu\n\n"
             "\tcolumn Cu\n\t\tdataType: int64\n\t\tisNameInferred\n\t\tsummarizeBy: none\n\t\tsourceColumn: [Cu]\n\n"
             "\tpartition TyLeChiPhi = calculated\n\t\tmode: import\n"
             '\t\tsource = DATATABLE("Co:Cu", STRING, "Cu", INTEGER, {{"1:1", 1}, {"1:2", 2}, {"1:4", 4}})\n\n')
    write(SM / "definition" / "tables" / "TyLeChiPhi.tmdl", calc)
    rel = ""
    for i, (ft, fc, tt, tc) in enumerate(RELATIONSHIPS, 1):
        rel += f"relationship r{i}_{ft}_{tt}\n\tfromColumn: {ft}.{q(fc)}\n\ttoColumn: {tt}.{q(tc)}\n\n"
    write(SM / "definition" / "relationships.tmdl", rel)


# =====================================================================================
# 2. BÁO CÁO (PBIR)
# =====================================================================================
def fld(table, prop, kind="Measure"):
    return {kind: {"Expression": {"SourceRef": {"Entity": table}}, "Property": prop}}


def proj(table, prop, kind="Measure", ten=None):
    d = {"field": fld(table, prop, kind), "queryRef": f"{table}.{prop}", "nativeQueryRef": prop}
    if ten:  # tên hiển thị ngắn trên chú giải / tiêu đề cột (không đổi tên measure)
        d["displayName"] = ten
    return d


def lit(v):
    return {"expr": {"Literal": {"Value": v}}}


MAU = {"xanh": "#257de0", "cam": "#f47230", "ngoc": "#00b894", "xam": "#9c9c9c", "do": "#ec4647",
       "dam": "#1f3a5f", "chu": "#191919", "chu2": "#5f6368", "nen": "#f6f7f9", "vien": "#e3e6ea"}

# Theme riêng: màu theo VAI TRÒ (giống web app) – xanh = khôi phục/đề xuất, cam = cách hiện tại, xám = thô, đỏ = hết hàng
THEME = {
    "name": "FreshRetail",
    "dataColors": [MAU["xanh"], MAU["cam"], MAU["ngoc"], MAU["xam"], MAU["dam"], MAU["do"], "#7b61ff", "#f2a600"],
    "foreground": MAU["chu"], "foregroundNeutralSecondary": MAU["chu2"], "foregroundNeutralTertiary": "#9aa0a6",
    "background": "#ffffff", "backgroundLight": MAU["nen"], "backgroundNeutral": "#d0d4da",
    "tableAccent": MAU["xanh"], "good": "#0a6b1f", "neutral": "#f2a600", "bad": "#b42318",
    "textClasses": {
        "callout": {"fontSize": 26, "fontFace": "Segoe UI Semibold", "color": MAU["chu"]},
        "title": {"fontSize": 12, "fontFace": "Segoe UI Semibold", "color": MAU["dam"]},
        "header": {"fontSize": 11, "fontFace": "Segoe UI Semibold", "color": MAU["dam"]},
        "label": {"fontSize": 10, "fontFace": "Segoe UI", "color": MAU["chu2"]},
    },
    "visualStyles": {
        "*": {"*": {
            "background": [{"show": True, "color": {"solid": {"color": "#ffffff"}}, "transparency": 0}],
            "border": [{"show": True, "color": {"solid": {"color": MAU["vien"]}}, "radius": 12}],
            "dropShadow": [{"show": False}],
            "title": [{"show": True, "fontColor": {"solid": {"color": MAU["dam"]}}, "fontSize": 11, "bold": True,
                       "fontFamily": "Segoe UI Semibold"}],
            "padding": [{"top": 8, "bottom": 8, "left": 10, "right": 10}],
            "valueAxis": [{"gridlineColor": {"solid": {"color": "#eceef1"}}, "gridlineStyle": "solid"}],
            "legend": [{"show": True, "position": "Top", "fontSize": 9, "labelColor": {"solid": {"color": MAU["chu"]}}}],
        }},
        "page": {"*": {
            "background": [{"color": {"solid": {"color": MAU["nen"]}}, "transparency": 0}],
            "outspace": [{"color": {"solid": {"color": MAU["nen"]}}, "transparency": 0}],
        }},
        "tableEx": {"*": {
            "grid": [{"gridVertical": False, "gridHorizontal": True, "gridHorizontalColor": {"solid": {"color": "#eceef1"}},
                      "rowPadding": 4, "textSize": 10}],
            "columnHeaders": [{"fontColor": {"solid": {"color": MAU["dam"]}}, "backColor": {"solid": {"color": "#eef5fd"}},
                               "bold": True, "fontSize": 10}],
            "values": [{"fontColorPrimary": {"solid": {"color": MAU["chu"]}}, "backColorPrimary": {"solid": {"color": "#ffffff"}},
                        "backColorSecondary": {"solid": {"color": "#fafbfc"}}}],
        }},
        "card": {"*": {"labels": [{"color": {"solid": {"color": MAU["chu"]}}, "fontSize": 24}]}},
        # theme gốc để innerPadding 50% → thanh quá mảnh, Power BI ẩn nhãn của thanh thứ 2 trong mỗi cặp
        "clusteredBarChart": {"*": {"categoryAxis": [{"innerPadding": 8}], "layout": [{"clusteredGapSize": 2}],
                                    "labels": [{"fontSize": 9}]}},
    },
}


def color(hex_):
    return {"solid": {"color": lit(f"'{hex_}'")}}


# hiện ĐỦ số (875.331 thay vì 875K): với dashboard số liệu, làm tròn đơn vị che mất độ chính xác
CARD_OBJ = {"categoryLabels": [{"properties": {"show": lit("false")}}],
            "labels": [{"properties": {"labelDisplayUnits": lit("1D")}}]}
# 7 điểm dữ liệu: đường thẳng + chấm; đường cong làm mượt sẽ vẽ ra giá trị không tồn tại giữa các ngày
DUONG_THANG = {"lineStyles": [{"properties": {"lineChartType": lit("'straight'"), "showMarker": lit("true")}}]}
DUONG_THANG_KHONG_CHAM = {"lineStyles": [{"properties": {"lineChartType": lit("'straight'")}}]}
NHAN = {"labels": [{"properties": {"show": lit("true")}}]}
# thanh ngang 2 chuỗi: bỏ trục giá trị (nhãn đã ghi số) để thanh đủ dày cho nhãn của CẢ HAI chuỗi
NHAN_THANH = {**NHAN, "valueAxis": [{"properties": {"show": lit("false")}}]}
AN_DAU_SLICER = {"header": [{"properties": {"show": lit("false")}}]}
KHONG_TONG = {"total": [{"properties": {"totals": lit("false")}}]}
CATEGORICAL_AXIS = {"categoryAxis": [{"properties": {"axisType": lit("'Categorical'")}}]}


def mau_chuoi(*cap):
    """Màu cố định cho từng chuỗi số: cap = (bảng, measure, mã màu)."""
    return {"dataPoint": [{"properties": {"fill": color(c)}, "selector": {"metadata": f"{t}.{m}"}} for t, m, c in cap]}


def mau_tat_ca(hex_):
    return {"dataPoint": [{"properties": {"fill": color(hex_)}}]}


class Page:
    def __init__(self, pid, name):
        self.pid, self.name, self.visuals, self.z = pid, name, [], 0

    def _push(self, vid, x, y, w, h, visual):
        self.z += 1
        self.visuals.append({"$schema": VISUAL_SCHEMA, "name": vid,
                             "position": {"x": x, "y": y, "z": self.z * 1000, "width": w, "height": h, "tabOrder": self.z * 1000},
                             "visual": visual})

    def add(self, vid, vtype, x, y, w, h, roles: dict, title=None, sort=None, objects=None, phu=None):
        visual: dict[str, Any] = {"visualType": vtype, "query": {"queryState": {r: {"projections": p} for r, p in roles.items()}},
                                  "drillFilterOtherVisuals": True}
        if sort:
            visual["query"]["sortDefinition"] = {"sort": [{"field": sort[0], "direction": sort[1]}], "isDefaultSort": True}
        # phụ đề: dùng cho chú thích ngắn (đơn vị, cơ sở tính); nếu không có thì tắt phụ đề tiếng Anh tự sinh
        visual["visualContainerObjects"] = {"subTitle": [{"properties": (
            {"show": lit("true"), "text": lit(f"'{phu}'"), "fontColor": color(MAU["chu2"]), "fontSize": lit("9D")}
            if phu else {"show": lit("false")})}]}
        if title:
            visual["visualContainerObjects"]["title"] = [{"properties": {"show": lit("true"), "text": lit(f"'{title}'")}}]
        if objects:
            visual["objects"] = objects
        self._push(vid, x, y, w, h, visual)

    def card(self, vid, x, y, table, measure, title, w=290, phu=None, h=100):
        self.add(vid, "card", x, y, w, h, {"Values": [proj(table, measure)]}, title, objects=CARD_OBJ, phu=phu)

    def text(self, vid, x, y, w, h, doan, nen=None, vien=None):
        """Hộp chữ. doan = danh sách đoạn; mỗi đoạn = danh sách (chữ, kiểu) với kiểu ∈ tieu_de/dam/thuong/nho/to."""
        kieu = {"to": {"fontSize": "15pt", "fontWeight": "bold", "color": MAU["dam"]},
                "tieu_de": {"fontSize": "11pt", "fontWeight": "bold", "color": MAU["dam"]},
                "dam": {"fontSize": "10pt", "fontWeight": "bold", "color": MAU["chu"]},
                "thuong": {"fontSize": "10pt", "color": MAU["chu"]},
                "nho": {"fontSize": "9.5pt", "color": MAU["chu2"]}}
        para = [{"textRuns": [{"value": t, "textStyle": {"fontFamily": "Segoe UI", **kieu[k]}} for t, k in d]} for d in doan]
        vco = {"background": [{"properties": ({"show": lit("true"), "color": color(nen), "transparency": lit("0D")}
                                              if nen else {"show": lit("false")})}],
               "border": [{"properties": ({"show": lit("true"), "color": color(vien), "radius": lit("12D")}
                                          if vien else {"show": lit("false")})}],
               "title": [{"properties": {"show": lit("false")}}],
               "subTitle": [{"properties": {"show": lit("false")}}]}
        self._push(vid, x, y, w, h, {"visualType": "textbox",
                                     "objects": {"general": [{"properties": {"paragraphs": para}}]},
                                     "visualContainerObjects": vco, "drillFilterOtherVisuals": True})

    def header(self, tieu_de, mo_ta):
        self.text("hdr", 12, 0, 1256, 70, [[(tieu_de, "to")], [(mo_ta, "nho")]])


def chu_thich(p, vid, x, y, w, h, tieu_de, dong):
    p.text(vid, x, y, w, h, [[(tieu_de, "tieu_de")]] + [[(a, "dam"), (b, "thuong")] if b else [(a, "thuong")] for a, b in dong],
           nen="#eef5fd", vien="#cfe0f5")


def build_report():
    if RP.exists():
        shutil.rmtree(RP)
    with zipfile.ZipFile(PBIX) as z:
        report_json = json.loads(z.read("Report/definition/report.json"))
        version_json = json.loads(z.read("Report/definition/version.json"))
        theme_items = report_json["resourcePackages"][0]["items"]
        for it in theme_items:
            data = z.read(f"Report/StaticResources/SharedResources/{it['path']}")
            (RP / "StaticResources" / "SharedResources" / Path(it["path"]).parent).mkdir(parents=True, exist_ok=True)
            (RP / "StaticResources" / "SharedResources" / it["path"]).write_bytes(data)
    # đăng ký theme riêng (RegisteredResources) chồng lên theme gốc
    wjson(RP / "StaticResources" / "RegisteredResources" / "FreshRetail_theme.json", THEME)
    report_json["themeCollection"]["customTheme"] = {
        "name": "FreshRetail_theme.json", "reportVersionAtImport": report_json["themeCollection"]["baseTheme"]["reportVersionAtImport"],
        "type": "RegisteredResources"}
    report_json["resourcePackages"].append({"name": "RegisteredResources", "type": "RegisteredResources",
                                            "items": [{"name": "FreshRetail_theme.json", "path": "FreshRetail_theme.json",
                                                       "type": "CustomTheme"}]})
    wjson(RP / "definition.pbir", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definitionProperties/2.0.0/schema.json",
        "version": "4.0", "datasetReference": {"byPath": {"path": f"../{NAME}.SemanticModel"}}})
    wjson(RP / "definition" / "report.json", report_json)
    wjson(RP / "definition" / "version.json", version_json)

    pages = []
    Y_THE, Y_GIUA, Y_DUOI = 74, 186, 444   # hàng thẻ / hàng biểu đồ giữa / hàng dưới
    # ---------------------------------------------------------------- Trang 1
    p = Page("p1tongquan", "1. Tổng quan hết hàng")
    p.header("Hết hàng che mất bao nhiêu nhu cầu?",
             "90 ngày train · nhu cầu khôi phục = doanh số quan sát + phần bị mất trong các giờ hết hàng (mô hình khôi phục kết hợp)")
    p.card("c1", 20, Y_THE, "FactDaily", "Tỷ lệ ngày hết hàng", "Ngày có hết hàng", w=295, phu="% ngày chuỗi có ≥ 1 giờ hết hàng")
    p.card("c2", 335, Y_THE, "FactDaily", "Tỷ lệ nhu cầu bị mất", "Nhu cầu bị mất", w=295, phu="% trên tổng nhu cầu khôi phục")
    p.card("c3", 650, Y_THE, "FactDaily", "Nhu cầu bị mất", "Đơn vị hàng bị mất", w=295, phu="tổng 90 ngày, toàn chuỗi")
    p.card("c4", 965, Y_THE, "FactDaily", "Số chuỗi", "Chuỗi cửa hàng × sản phẩm", w=295, phu="đơn vị dự báo")
    p.add("v1", "clusteredColumnChart", 20, Y_GIUA, 620, 245,
          {"Category": [proj("HourProfile", "hour", "Column", "Giờ")], "Y": [proj("HourProfile", "Tỷ lệ hết hàng theo giờ", ten="Tỷ lệ hết hàng")]},
          "Tỷ lệ đang hết hàng theo giờ trong ngày", objects={**mau_tat_ca(MAU["do"]), **CATEGORICAL_AXIS, **NHAN},
          phu="Trung bình có trọng số theo số quan sát của 32 ngành · 6h–21h")
    p.add("v2", "lineChart", 660, Y_GIUA, 600, 245,
          {"Category": [proj("DimDate", "date", "Column")],
           "Y": [proj("FactDaily", "Doanh số quan sát"), proj("FactDaily", "Nhu cầu khôi phục")]},
          "Doanh số quan sát và nhu cầu khôi phục theo ngày",
          objects={**mau_chuoi(("FactDaily", "Doanh số quan sát", MAU["xam"]), ("FactDaily", "Nhu cầu khôi phục", MAU["xanh"])),
                   **DUONG_THANG_KHONG_CHAM},
          phu="Khoảng cách giữa 2 đường = nhu cầu bị mất do hết hàng")
    p.add("v3", "tableEx", 20, Y_DUOI, 620, 262,
          {"Values": [proj("DimStore", "store_id", "Column", "Cửa hàng"), proj("DimStore", "city_id", "Column", "Thành phố"),
                      proj("FactDaily", "Tỷ lệ ngày hết hàng", ten="Ngày hết hàng"),
                      proj("FactDaily", "Tỷ lệ nhu cầu bị mất", ten="Nhu cầu mất (%)"),
                      proj("FactDaily", "Nhu cầu bị mất", ten="Nhu cầu mất (đv)")]},
          "Cửa hàng mất nhiều nhu cầu nhất", sort=(fld("FactDaily", "Tỷ lệ nhu cầu bị mất"), "Descending"))
    p.add("v4", "clusteredColumnChart", 660, Y_DUOI, 600, 262,
          {"Category": [proj("DimProduct", "first_category_id", "Column", "Ngành cấp 1")],
           "Y": [proj("FactDaily", "Tỷ lệ ngày hết hàng", ten="Tỷ lệ ngày hết hàng")]},
          "Tỷ lệ ngày hết hàng theo ngành cấp 1", sort=(fld("FactDaily", "Tỷ lệ ngày hết hàng"), "Descending"),
          objects={**mau_tat_ca(MAU["do"]), **CATEGORICAL_AXIS}, phu="Mã ngành ẩn danh trong bộ dữ liệu")
    pages.append(p)
    # ---------------------------------------------------------------- Trang 2
    p = Page("p2dubao", "2. Dự báo và kiểm định")
    p.header("Dự báo ngày mai chính xác đến đâu?",
             "Chấm điểm trên 7 ngày eval, chỉ các ngày ĐỦ HÀNG (doanh số = nhu cầu thật) · huấn luyện trên 90 ngày train")
    the = [("WAPE TB 7 ngày", "WAPE · TB 7 ngày (hiện tại)", "càng thấp càng tốt"),
           ("WAPE LightGBM thô", "WAPE · LightGBM thô", "học trên doanh số bị che"),
           ("WAPE LightGBM khôi phục", "WAPE · LightGBM khôi phục", "mô hình đề xuất"),
           ("WPE LightGBM thô", "Độ lệch · LightGBM thô", "âm = dự báo thiếu"),
           ("WPE LightGBM khôi phục", "Độ lệch · LightGBM khôi phục", "gần 0 = không thiên lệch")]
    for i, (m, t, phu) in enumerate(the):
        p.card(f"c{i + 1}", 20 + i * 251, Y_THE, "FactForecast", m, t, w=236, phu=phu)
    p.add("v1", "clusteredBarChart", 20, Y_GIUA, 400, 245,
          {"Category": [proj("DimSeries", "toc_do_ban", "Column", "Tốc độ bán")],
           "Y": [proj("FactForecast", "WAPE LightGBM thô", ten="LightGBM thô"),
                 proj("FactForecast", "WAPE LightGBM khôi phục", ten="LightGBM khôi phục")]},
          "WAPE theo tốc độ bán",
          objects={**mau_chuoi(("FactForecast", "WAPE LightGBM thô", MAU["xam"]),
                               ("FactForecast", "WAPE LightGBM khôi phục", MAU["xanh"])), **NHAN_THANH},
          phu="Chia 4 nhóm theo doanh số TB 90 ngày train")
    p.add("v2", "clusteredBarChart", 440, Y_GIUA, 400, 245,
          {"Category": [proj("DimSeries", "mau_nhu_cau", "Column", "Mẫu nhu cầu")],
           "Y": [proj("FactForecast", "WAPE LightGBM thô", ten="LightGBM thô"),
                 proj("FactForecast", "WAPE LightGBM khôi phục", ten="LightGBM khôi phục")]},
          "WAPE theo mẫu nhu cầu (Syntetos–Boylan)",
          objects={**mau_chuoi(("FactForecast", "WAPE LightGBM thô", MAU["xam"]),
                            ("FactForecast", "WAPE LightGBM khôi phục", MAU["xanh"])), **NHAN_THANH},
          phu="Phân loại theo độ đều và tần suất có bán")
    chu_thich(p, "t1", 860, Y_GIUA, 400, 245, "Cách đọc chỉ số", [
        ("WAPE", " = Σ|dự báo − thực tế| / Σ thực tế. Sai số trên mỗi đơn vị nhu cầu; càng thấp càng tốt."),
        ("WPE", " = Σ(dự báo − thực tế) / Σ thực tế. Âm: dự báo thiếu → dễ hết hàng; dương: dự báo dư."),
        ("Ngày hết hàng bị loại", " khi chấm vì doanh số hôm đó thấp hơn nhu cầu thật."),
        ("Không dùng MAPE:", " không tính được khi thực tế = 0 và phóng đại sai số ở hàng bán chậm."),
    ])
    p.add("v3", "lineChart", 20, Y_DUOI, 620, 262,
          {"Category": [proj("DimDate", "date", "Column", "Ngày")],
           "Y": [proj("FactForecast", "Nhu cầu thực tế (eval đủ hàng)", ten="Thực tế"),
                 proj("FactForecast", "Dự báo khôi phục (ngày đủ hàng)", ten="LightGBM khôi phục"),
                 proj("FactForecast", "Dự báo thô (ngày đủ hàng)", ten="LightGBM thô"),
                 proj("FactForecast", "TB 7 ngày (ngày đủ hàng)", ten="TB 7 ngày")]},
          "Thực tế và dự báo ngày mai – 7 ngày eval",
          objects={**mau_chuoi(("FactForecast", "Nhu cầu thực tế (eval đủ hàng)", MAU["dam"]),
                               ("FactForecast", "Dự báo khôi phục (ngày đủ hàng)", MAU["xanh"]),
                               ("FactForecast", "Dự báo thô (ngày đủ hàng)", MAU["xam"]),
                               ("FactForecast", "TB 7 ngày (ngày đủ hàng)", MAU["cam"])), **DUONG_THANG},
          phu="Tổng trên các dòng đủ hàng – cùng cơ sở với WAPE")
    p.add("v4", "tableEx", 660, Y_DUOI, 600, 262,
          {"Values": [proj("Metrics", "ten_phuong_phap", "Column", "Mô hình"), proj("Metrics", "WAPE (kiểm định)", ten="WAPE"),
                      proj("Metrics", "WPE (kiểm định)", ten="WPE")]},
          "Bảng kiểm định chính thức (ml.Metrics, lần chạy toàn chuỗi)",
          sort=(fld("Metrics", "WAPE (kiểm định)"), "Ascending"), objects=KHONG_TONG,
          phu="Số do pipeline ghi; phải trùng với các thẻ DAX ở trên")
    pages.append(p)
    # ---------------------------------------------------------------- Trang 3
    p = Page("p3nhaphang", "3. Đề xuất nhập hàng")
    p.header("Ngày mai nên nhập bao nhiêu?",
             "Lượng nhập = phân vị τ = Cu/(Cu+Co) của nhu cầu khôi phục (newsvendor) · chi phí và đáp ứng chấm trên ngày đủ hàng")
    p.add("s1", "slicer", 20, Y_THE, 200, 200, {"Values": [proj("TyLeChiPhi", "Co:Cu", "Column")]},
          "Hàng hư : mất bán", objects={"selection": [{"properties": {"singleSelect": lit("true")}}], **AN_DAU_SLICER},
          phu="Mặc định 1:4 nếu chưa chọn")
    p.add("s2", "slicer", 20, 286, 200, 80, {"Values": [proj("DimStore", "store_id", "Column")]}, "Cửa hàng",
          objects={"data": [{"properties": {"mode": lit("'Dropdown'")}}], **AN_DAU_SLICER})
    chu_thich(p, "t1", 20, 378, 200, 328, "Đọc thế nào?", [
        ("Co:Cu", " = thiệt hại 1 đơn vị hàng hư so với 1 đơn vị mất bán."),
        ("Hàng tươi lãi cao", " → mất bán đắt hơn → nhập ở phân vị cao hơn."),
        ("Cách hiện tại", " = nhập bằng trung bình 7 ngày trước."),
        ("Chi phí", " = Cu × thiếu + Co × thừa, cộng trên các ngày đủ hàng."),
    ])
    p.card("c1", 240, Y_THE, "FactForecast", "Chi phí giảm so với hiện tại", "Chi phí giảm so với TB 7 ngày", w=330,
           phu="1 − chi phí đề xuất / chi phí hiện tại")
    p.card("c2", 585, Y_THE, "FactForecast", "Tỷ lệ đáp ứng (đề xuất)", "Đáp ứng nhu cầu · đề xuất", w=330,
           phu="% nhu cầu được phục vụ")
    p.card("c3", 930, Y_THE, "FactForecast", "Tỷ lệ đáp ứng (hiện tại)", "Đáp ứng nhu cầu · cách hiện tại", w=330,
           phu="nhập theo TB 7 ngày")
    p.add("v1", "clusteredColumnChart", 240, Y_GIUA, 1020, 245,
          {"Category": [proj("DimDate", "date", "Column", "Ngày")],
           "Y": [proj("FactForecast", "Nhập đề xuất (ngày đủ hàng)", ten="Nhập đề xuất"),
                 proj("FactForecast", "TB 7 ngày (ngày đủ hàng)", ten="Nhập theo TB 7 ngày (hiện tại)"),
                 proj("FactForecast", "Nhu cầu thực tế (eval đủ hàng)", ten="Nhu cầu thực tế")]},
          "Lượng nhập đề xuất, cách hiện tại và nhu cầu thực tế theo ngày",
          objects=mau_chuoi(("FactForecast", "Nhập đề xuất (ngày đủ hàng)", MAU["xanh"]),
                            ("FactForecast", "TB 7 ngày (ngày đủ hàng)", MAU["cam"]),
                            ("FactForecast", "Nhu cầu thực tế (eval đủ hàng)", MAU["dam"])),
          phu="Tổng trên các dòng đủ hàng – nơi biết nhu cầu thật để so")
    p.add("v2", "tableEx", 240, Y_DUOI, 540, 262,
          {"Values": [proj("DimDate", "date", "Column", "Ngày"), proj("DimSeries", "product_id", "Column", "Sản phẩm"),
                      proj("FactForecast", "Lượng nhập đề xuất", ten="Đề xuất"),
                      proj("FactForecast", "Nhập theo TB 7 ngày", ten="TB 7 ngày"),
                      proj("FactForecast", "Doanh số thực tế", ten="Bán thực tế"),
                      proj("FactForecast", "Tình trạng", ten="Tình trạng")]},
          "Lượng nên nhập theo sản phẩm và ngày",
          phu="Chọn 1 cửa hàng để xem từng sản phẩm")
    p.add("v3", "tableEx", 795, Y_DUOI, 465, 262,
          {"Values": [proj("Metrics", "ten_phuong_phap", "Column", "Chính sách"),
                      proj("Metrics", "Chi phí so với TB 7 ngày (kiểm định)", ten="Chi phí / TB7"),
                      proj("Metrics", "Đáp ứng nhu cầu (kiểm định)", ten="Đáp ứng")]},
          "Kiểm định toàn chuỗi (ml.Metrics)",
          sort=(fld("Metrics", "Chi phí so với TB 7 ngày (kiểm định)"), "Ascending"), objects=KHONG_TONG,
          phu="Toàn chuỗi, theo tỷ lệ đang chọn · khớp các thẻ khi chọn All")
    pages.append(p)
    # ---------------------------------------------------------------- Trang 4
    p = Page("p4chatluong", "4. Dữ liệu và kiểm chứng")
    p.header("Dữ liệu có đáng tin? Khôi phục có đúng?",
             "Kiểm tra chất lượng lớp Silver và thí nghiệm E1: che bớt giờ của ngày đủ hàng rồi thử khôi phục lại")
    p.card("c1", 20, Y_THE, "FactDaily", "Tỷ lệ ngày ngoại lai", "Ngày ngoại lai", w=300, phu="% trên ngày đủ hàng (train)")
    p.card("c2", 335, Y_THE, "Metrics", "E1 WAPE giờ bị che – đề xuất", "E1 · WAPE giờ bị che", w=300,
           phu="khôi phục kết hợp, chỉ giờ bị che")
    p.card("c3", 650, Y_THE, "Metrics", "E1 WAPE cả ngày – đề xuất", "E1 · WAPE cả ngày", w=300, phu="khôi phục kết hợp, tổng ngày")
    p.card("c4", 965, Y_THE, "Metrics", "E1 WPE cả ngày – đề xuất", "E1 · Độ lệch cả ngày", w=295, phu="gần 0 = không thiên lệch")
    p.add("v1", "tableEx", 20, Y_GIUA, 820, 520,
          {"Values": [proj("DQReport", "stt", "Column", "STT"), proj("DQReport", "kiem_tra", "Column", "Kiểm tra"),
                      proj("DQReport", "ket_qua", "Column", "Kết quả"), proj("DQReport", "xu_ly", "Column", "Xử lý")]},
          "Kết quả kiểm tra chất lượng dữ liệu (lớp Silver)", sort=(fld("DQReport", "stt", "Column"), "Ascending"), objects=KHONG_TONG)
    p.add("v2", "tableEx", 855, Y_GIUA, 405, 245,
          {"Values": [proj("Metrics", "ten_phuong_phap", "Column", "Cách khôi phục"),
                      proj("Metrics", "WAPE giờ bị che (E1)", ten="WAPE giờ che"),
                      proj("Metrics", "WAPE cả ngày (E1)", ten="Cả ngày"),
                      proj("Metrics", "WPE cả ngày (E1)", ten="WPE")]},
          "E1 · So sánh cách khôi phục", sort=(fld("Metrics", "WAPE cả ngày (E1)"), "Ascending"), objects=KHONG_TONG,
          phu="Doanh số thô = coi giờ bị che là 0 (không khôi phục)")
    chu_thich(p, "t1", 855, Y_DUOI, 405, 262, "Thí nghiệm E1 làm gì?", [
        ("Bước 1:", " lấy các ngày đủ hàng – biết doanh số thật từng giờ."),
        ("Bước 2:", " giả lập hết hàng từ một giờ ngẫu nhiên đến cuối ngày (giờ bắt đầu lấy theo phân phối hết hàng thật)."),
        ("Bước 3:", " khôi phục phần bị che rồi so với doanh số thật đã giấu."),
        ("Kết luận:", " cách nào sai số thấp hơn thì dùng để khôi phục nhu cầu cho 90 ngày train."),
    ])
    pages.append(p)

    for pg in pages:
        base = RP / "definition" / "pages" / pg.pid
        wjson(base / "page.json", {"$schema": PAGE_SCHEMA, "name": pg.pid, "displayName": pg.name,
                                   "displayOption": "FitToPage", "height": 720, "width": 1280})
        for v in pg.visuals:
            wjson(base / "visuals" / v["name"] / "visual.json", v)
    wjson(RP / "definition" / "pages" / "pages.json", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/item/report/definition/pagesMetadata/1.1.0/schema.json",
        "pageOrder": [p.pid for p in pages], "activePageName": pages[0].pid})


def main():
    build_semantic_model()
    build_report()
    wjson(HERE / f"{NAME}.pbip", {
        "$schema": "https://developer.microsoft.com/json-schemas/fabric/pbip/pbipProperties/1.0.0/schema.json",
        "version": "1.0", "artifacts": [{"report": {"path": f"{NAME}.Report"}}], "settings": {"enableAutoRecovery": True}})
    n = sum(1 for _ in RP.rglob("visual.json"))
    print(f"Đã tạo {NAME}.pbip: {len(TABLES) + 1} bảng, {sum(len(v) for v in MEASURES.values())} measure, "
          f"{len(RELATIONSHIPS)} quan hệ, 4 trang + theme riêng, {n} visual")


if __name__ == "__main__":
    main()
