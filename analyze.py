import json
from itertools import permutations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from prepare import MONTHLY, ROOT


REFORM = pd.Timestamp("2024-07-01")
MONTHS_RU = ["Январь", "Февраль", "Март", "Апрель", "Май", "Июнь", "Июль", "Август",
             "Сентябрь", "Октябрь", "Ноябрь", "Декабрь"]


def annuity(principal, rate_pct, term_months):
    monthly_rate = rate_pct / 1200
    # log1p/expm1 keep the denominator stable for very small rates.
    with np.errstate(divide="ignore", invalid="ignore"):
        denominator = -np.expm1(-term_months * np.log1p(monthly_rate))
        interest_payment = principal * monthly_rate / denominator
    return np.where(monthly_rate == 0, principal / term_months, interest_payment)


def monthly_metrics(data):
    data = data.copy()
    data["avg_loan_rub"] = data["volume_mln"] * 1_000_000 / data["loans"]
    data["payment_rub"] = annuity(data.avg_loan_rub, data.rate_pct, data.term_months)
    data["overdue_share"] = data["overdue_mln"] / data["balance_mln"]

    prior = data[["month", "loans", "avg_loan_rub", "volume_mln", "payment_rub"]].copy()
    prior["month"] = prior["month"] + pd.DateOffset(years=1)
    prior = prior.rename(columns={key: f"{key}_prior" for key in prior if key != "month"})
    data = data.merge(prior, on="month", how="left", validate="one_to_one")
    data["volume_yoy"] = data["volume_mln"] / data["volume_mln_prior"] - 1
    data["payment_yoy"] = data["payment_rub"] / data["payment_rub_prior"] - 1
    # Symmetric decomposition: allocate half of the interaction to each factor.
    data["count_contribution_mln"] = (
        (data.loans - data.loans_prior) * (data.avg_loan_rub + data.avg_loan_rub_prior) / 2_000_000
    )
    data["size_contribution_mln"] = (
        (data.avg_loan_rub - data.avg_loan_rub_prior) * (data.loans + data.loans_prior) / 2_000_000
    )
    covered = data.volume_mln_prior.notna()
    np.testing.assert_allclose(
        (data.count_contribution_mln + data.size_contribution_mln)[covered],
        (data.volume_mln - data.volume_mln_prior)[covered], atol=1e-8,
    )
    return data


def payment_contributions(prior, current):
    names = ("avg_loan_rub", "rate_pct", "term_months")
    old = {key: prior[key] for key in names}
    new = {key: current[key] for key in names}
    contributions = dict.fromkeys(names, 0.0)
    for order in permutations(names):
        inputs = old.copy()
        previous_payment = float(annuity(*inputs.values()))
        for key in order:
            inputs[key] = new[key]
            next_payment = float(annuity(*inputs.values()))
            contributions[key] += (next_payment - previous_payment) / 6
            previous_payment = next_payment
    np.testing.assert_allclose(sum(contributions.values()), current.payment_rub - prior.payment_rub)
    return contributions


def fit(formula, data, lags=3):
    return smf.ols(formula, data=data, missing="raise").fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True}, use_t=True
    )


def percent_change(beta):
    return 100 * np.expm1(beta)


def effect(result, name):
    low, high = result.conf_int().loc[name]
    return {"percent": percent_change(result.params[name]), "low": percent_change(low),
            "high": percent_change(high), "p_value": result.pvalues[name], "n": int(result.nobs)}


def run_models(data):
    frame = data.assign(calendar_month=data.month.dt.month, year=data.month.dt.year,
                        log_loans=np.log(data.loans))
    full_year = frame.groupby("year")["month"].transform("size").eq(12)
    season = fit("log_loans ~ C(calendar_month) + C(year)", frame.loc[full_year])
    contrasts = [{"calendar_month": 1, "month_name": MONTHS_RU[0],
                  "percent": 0.0, "low": 0.0, "high": 0.0, "n": int(season.nobs)}]
    for number, name in enumerate(MONTHS_RU[1:], 2):
        contrasts.append({"calendar_month": number, "month_name": name,
                          **effect(season, f"C(calendar_month)[T.{number}]")})
    restrictions = ", ".join(f"C(calendar_month)[T.{month}] = 0" for month in range(2, 13))
    season_p = float(season.f_test(restrictions).pvalue)

    frame["dlog_loans"] = frame.log_loans.diff()
    frame["lag_rate_change"] = frame.rate_pct.diff().shift(1)
    rate_data = frame.dropna(subset=["dlog_loans", "lag_rate_change"])
    rates = fit("dlog_loans ~ lag_rate_change + C(calendar_month) + C(year)", rate_data)
    rates_alt = fit("dlog_loans ~ lag_rate_change + C(calendar_month) + C(year)", rate_data, lags=6)

    month_offset = (frame.month.dt.year - REFORM.year) * 12 + frame.month.dt.month - REFORM.month
    frame["month_offset"] = month_offset
    frame["post"] = month_offset.ge(0).astype(int)
    frame["post_trend"] = month_offset.clip(lower=0)
    frame["june_2024"] = month_offset.eq(-1).astype(int)
    reform = fit("log_loans ~ month_offset + post + post_trend + june_2024 + C(calendar_month)", frame)
    frame["fitted_loans"] = np.exp(reform.predict(frame))
    without_break = frame.assign(post=0, post_trend=0, june_2024=0)
    frame["pretrend_loans"] = np.exp(reform.predict(without_break)).where(frame["post"].eq(1))

    effects = {
        "season_joint_p": season_p,
        "season_years": sorted(frame.loc[full_year, "year"].unique().tolist()),
        "lagged_rate": effect(rates, "lag_rate_change"),
        "lagged_rate_hac6": effect(rates_alt, "lag_rate_change"),
        "reform_level": effect(reform, "post"),
        "reform_monthly_trend_change": effect(reform, "post_trend"),
    }
    return pd.DataFrame(contrasts), frame[["month", "fitted_loans", "pretrend_loans"]], effects


def main():
    data = monthly_metrics(pd.read_csv(MONTHLY, parse_dates=["month", "report_date"]))
    season, fits, effects = run_models(data)
    current = data.iloc[-1]
    prior = data.loc[data.month.eq(current.month - pd.DateOffset(years=1))].iloc[0]
    effects["payment_contributions_rub"] = payment_contributions(prior, current)
    effects["before_reform_year"] = data.loc[data.month.between(REFORM - pd.DateOffset(years=1),
                                                               REFORM - pd.offsets.MonthBegin(1)), "loans"].sum().item()
    effects["after_reform_year"] = data.loc[data.month.between(REFORM,
                                                              REFORM + pd.DateOffset(months=11)), "loans"].sum().item()
    data.merge(fits, on="month", validate="one_to_one").to_csv(
        ROOT / "data/mortgage_metrics.csv", index=False, float_format="%.10f", lineterminator="\n"
    )
    season.to_csv(ROOT / "data/seasonality.csv", index=False, float_format="%.10f", lineterminator="\n")
    (ROOT / "data/statistics.json").write_text(json.dumps(effects, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(data[["month", "loans", "volume_mln", "avg_loan_rub", "rate_pct", "term_months", "payment_rub",
                "count_contribution_mln", "size_contribution_mln"]].iloc[[-13, -1]].to_string(index=False))
    print(season.sort_values("percent", ascending=False).head(4).to_string(index=False))
    print(json.dumps(effects, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
