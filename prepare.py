from argparse import ArgumentParser
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data/source/cbr_rub_2020_plus.csv"
MONTHLY = ROOT / "data/mortgage_monthly.csv"
ANNUAL = ROOT / "data/mortgage_annual.csv"
FIRST_MONTH = pd.Timestamp("2020-01-01")

FIELDS = {
    "Отчетная дата": "report_date",
    "Количество предоставленных кредитов за месяц, единиц": "loans",
    "Объем предоставленных кредитов за месяц, млн руб.": "volume_mln",
    "Задолженность по предоставленным кредитам, млн руб., в том числе": "balance_mln",
    "просроченная задолженность по предоставленным кредитам, млн руб.": "overdue_mln",
    "Средневзвешенный срок кредитования по кредитам, выданным в течение месяца, месяцев": "term_months",
    "Средневзвешенная ставка по кредитам, выданным в течение месяца, %": "rate_pct",
}


def read_workbook(path: Path) -> pd.DataFrame:
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        series = {}
        for label, *values in workbook["в рублях"].values:
            key = FIELDS.get(" ".join(str(label).split()))
            if key:
                if key in series:
                    raise ValueError(f"Duplicate source row: {label}")
                series[key] = values
    finally:
        workbook.close()

    missing = set(FIELDS.values()) - series.keys()
    if missing:
        raise ValueError(f"Missing source rows: {sorted(missing)}")
    raw = pd.DataFrame(series).dropna(how="all")
    raw["report_date"] = pd.to_datetime(raw["report_date"], format="%d.%m.%Y")
    return raw


def load_monthly(workbook_path: Path | None = None) -> pd.DataFrame:
    raw = read_workbook(workbook_path) if workbook_path else pd.read_csv(SOURCE, parse_dates=["report_date"])
    raw.insert(0, "month", raw["report_date"] - pd.offsets.MonthBegin(1))
    raw = raw.loc[raw["month"].ge(FIRST_MONTH)].sort_values("month").reset_index(drop=True)
    expected = pd.date_range(FIRST_MONTH, raw["month"].max(), freq="MS")
    if not pd.DatetimeIndex(raw["month"]).equals(expected) or not raw["report_date"].dt.day.eq(1).all():
        raise ValueError("The source must contain one contiguous record per reporting month.")

    integers = ["loans", "volume_mln", "balance_mln", "overdue_mln"]
    numeric = integers + ["term_months", "rate_pct"]
    raw[numeric] = raw[numeric].apply(pd.to_numeric)
    if raw[numeric].isna().any().any() or (raw[numeric] < 0).any().any():
        raise ValueError("Missing or negative source value.")
    if (raw[["loans", "volume_mln", "balance_mln", "term_months"]] == 0).any().any():
        raise ValueError("A required monthly count, amount or term is zero.")
    if (raw["overdue_mln"] > raw["balance_mln"]).any():
        raise ValueError("Overdue debt exceeds the balance.")
    if (raw[integers] % 1 != 0).any().any():
        raise ValueError("The source units for counts or millions of rubles changed.")
    return raw.astype(dict.fromkeys(integers, "int64"))


def annual_totals(data: pd.DataFrame) -> pd.DataFrame:
    annual = data.groupby(data["month"].dt.year.rename("year")).agg(
        months=("month", "size"),
        loans=("loans", "sum"),
        volume_mln=("volume_mln", "sum"),
        last_month=("month", "max"),
    ).reset_index()
    annual["avg_loan_rub"] = annual.volume_mln * 1_000_000 / annual.loans
    return annual[["year", "months", "loans", "volume_mln", "avg_loan_rub", "last_month"]]


if __name__ == "__main__":
    parser = ArgumentParser(description="Prepare the CBR mortgage series and annual totals from 2020 onward.")
    parser.add_argument("--from-workbook", type=Path, help="Refresh the trimmed source snapshot from a CBR workbook.")
    args = parser.parse_args()
    data = load_monthly(args.from_workbook)
    if args.from_workbook:
        data.drop(columns="month").to_csv(SOURCE, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    data.to_csv(MONTHLY, index=False, date_format="%Y-%m-%d", lineterminator="\n")
    annual_totals(data).to_csv(ANNUAL, index=False, date_format="%Y-%m-%d", float_format="%.10f", lineterminator="\n")
    print(f"Prepared {len(data)} months, {data.month.min():%Y-%m} through {data.month.max():%Y-%m}")
