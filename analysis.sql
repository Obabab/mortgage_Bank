\set ON_ERROR_STOP on
\encoding UTF8

BEGIN;

CREATE TEMP TABLE mortgage_source (
    month date PRIMARY KEY CHECK (month >= DATE '2020-01-01'),
    report_date date NOT NULL CHECK (report_date = month + INTERVAL '1 month'),
    loans integer NOT NULL CHECK (loans > 0),
    volume_mln bigint NOT NULL CHECK (volume_mln > 0),
    balance_mln bigint NOT NULL CHECK (balance_mln > 0),
    overdue_mln bigint NOT NULL CHECK (overdue_mln BETWEEN 0 AND balance_mln),
    term_months numeric NOT NULL CHECK (term_months > 0),
    rate_pct numeric NOT NULL CHECK (rate_pct >= 0)
);

\copy mortgage_source FROM 'data/mortgage_monthly.csv' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')

CREATE TEMP VIEW mortgage_metrics AS
WITH inputs AS (
    SELECT *, volume_mln::numeric * 1000000 / loans AS avg_loan_rub,
           rate_pct / 1200 AS monthly_rate
    FROM mortgage_source
), payments AS (
    SELECT *,
           CASE WHEN monthly_rate = 0 THEN avg_loan_rub / term_months
                ELSE avg_loan_rub * monthly_rate / (1 - POWER(1 + monthly_rate, -term_months))
           END AS payment_rub
    FROM inputs
)
SELECT current.month, current.report_date, current.loans, current.volume_mln,
       current.balance_mln, current.overdue_mln, current.term_months, current.rate_pct,
       current.avg_loan_rub, current.payment_rub,
       current.overdue_mln::numeric / current.balance_mln AS overdue_share,
       current.volume_mln::numeric / prior.volume_mln - 1 AS volume_yoy,
       current.payment_rub / prior.payment_rub - 1 AS payment_yoy,
       (current.loans - prior.loans) * (current.avg_loan_rub + prior.avg_loan_rub) / 2000000 AS count_contribution_mln,
       (current.avg_loan_rub - prior.avg_loan_rub) * (current.loans + prior.loans) / 2000000 AS size_contribution_mln
FROM payments AS current
LEFT JOIN payments AS prior ON prior.month = current.month - INTERVAL '1 year';

CREATE TEMP VIEW mortgage_annual AS
SELECT EXTRACT(YEAR FROM month)::integer AS year, COUNT(*) AS months,
       SUM(loans) AS loans, SUM(volume_mln) AS volume_mln,
       SUM(volume_mln)::numeric * 1000000 / SUM(loans) AS avg_loan_rub,
       MAX(month) AS last_month
FROM mortgage_source
GROUP BY EXTRACT(YEAR FROM month);

-- 1. Annual totals and decomposition for comparable full calendar years.
SELECT current.year, current.months, current.loans, current.volume_mln,
       ROUND(current.avg_loan_rub, 2) AS avg_loan_rub,
       ROUND(100 * (current.volume_mln / prior.volume_mln - 1), 2) AS volume_yoy_pct,
       ROUND((current.loans - prior.loans) * (current.avg_loan_rub + prior.avg_loan_rub) / 2000000, 1)
           AS count_contribution_mln,
       ROUND((current.avg_loan_rub - prior.avg_loan_rub) * (current.loans + prior.loans) / 2000000, 1)
           AS size_contribution_mln
FROM mortgage_annual AS current
LEFT JOIN mortgage_annual AS prior ON prior.year = current.year - 1 AND prior.months = 12 AND current.months = 12
ORDER BY current.year;

-- 2. Calendar-month profile among complete calendar years (descriptive).
WITH normalized AS (
    SELECT month, EXTRACT(MONTH FROM month) AS month_number,
           loans / AVG(loans) OVER year_window AS index_to_year_mean,
           COUNT(*) OVER year_window AS months_in_year
    FROM mortgage_source
    WINDOW year_window AS (PARTITION BY EXTRACT(YEAR FROM month))
)
SELECT month_number, COUNT(*) AS years, ROUND(AVG(index_to_year_mean), 3) AS mean_index
FROM normalized WHERE months_in_year = 12
GROUP BY month_number ORDER BY month_number;

-- 3. Payment for a hypothetical mortgage with the month's origination parameters.
SELECT month, ROUND(avg_loan_rub) AS avg_loan_rub, rate_pct, term_months,
       ROUND(payment_rub) AS payment_rub, ROUND(100 * payment_yoy, 2) AS payment_yoy_pct
FROM mortgage_metrics ORDER BY month DESC LIMIT 13;

-- 4. Model input pairs. analyze.py runs the regression and calculates robust intervals.
WITH changes AS (
    SELECT month, LN(loans::numeric) - LN(LAG(loans) OVER chronology) AS dlog_loans,
           rate_pct - LAG(rate_pct) OVER chronology AS rate_change_pp
    FROM mortgage_source WINDOW chronology AS (ORDER BY month)
), lagged AS (
    SELECT month, dlog_loans, LAG(rate_change_pp) OVER (ORDER BY month) AS prior_rate_change_pp
    FROM changes
)
SELECT COUNT(*) AS months, CORR(dlog_loans, prior_rate_change_pp) AS raw_correlation
FROM lagged WHERE dlog_loans IS NOT NULL AND prior_rate_change_pp IS NOT NULL;

-- 5. Twelve months on either side of the change in subsidized mortgages.
SELECT CASE WHEN month < DATE '2024-07-01' THEN 'before' ELSE 'after' END AS period,
       COUNT(*) AS months, SUM(loans) AS loans, SUM(volume_mln) AS volume_mln
FROM mortgage_source
WHERE month >= DATE '2023-07-01' AND month < DATE '2025-07-01'
GROUP BY period ORDER BY MIN(month);

\copy (SELECT * FROM mortgage_metrics ORDER BY month) TO 'data/mortgage_sql.csv' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')
\copy (SELECT * FROM mortgage_annual ORDER BY year) TO 'data/mortgage_annual_sql.csv' WITH (FORMAT csv, HEADER true, ENCODING 'UTF8')

COMMIT;
