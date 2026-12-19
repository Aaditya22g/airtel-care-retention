-- name: q01_filter
SELECT
    subscriber_id,
    name,
    city,
    monthly_charges_inr
FROM subscribers
WHERE city IN ('Delhi', 'Pune')
  AND monthly_charges_inr BETWEEN 600 AND 900
  AND name LIKE 'A%'
ORDER BY monthly_charges_inr DESC, subscriber_id ASC
LIMIT 10 OFFSET 5;


-- name: q02_plan_summary
SELECT
    p.plan_id,
    COUNT(s.subscriber_id) AS subscribers,
    AVG(s.monthly_charges_inr) AS avg_charges_inr,
    SUM(s.churned) * 100.0 / COUNT(s.subscriber_id) AS churn_rate_pct
FROM plans AS p
INNER JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id
ORDER BY p.plan_id;


-- name: q03_plan_leftjoin
SELECT
    p.plan_id,
    p.plan_name,
    COUNT(s.subscriber_id) AS subscribers
FROM plans AS p
LEFT JOIN subscribers AS s
    ON p.plan_id = s.plan_id
GROUP BY p.plan_id, p.plan_name
ORDER BY p.plan_id;


-- name: q04_idle_agents
SELECT
    a.agent_id,
    a.agent_name
FROM agents AS a
LEFT JOIN tickets AS t
    ON a.agent_id = t.agent_id
WHERE t.ticket_id IS NULL
ORDER BY a.agent_id;


-- name: q05_set_operations
WITH
billing AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'Billing'
),
router AS (
    SELECT DISTINCT subscriber_id
    FROM tickets
    WHERE category = 'Router'
),
union_all_set AS (
    SELECT subscriber_id FROM billing
    UNION ALL
    SELECT subscriber_id FROM router
),
union_set AS (
    SELECT subscriber_id FROM billing
    UNION
    SELECT subscriber_id FROM router
),
intersect_set AS (
    SELECT subscriber_id FROM billing
    INTERSECT
    SELECT subscriber_id FROM router
),
billing_only_set AS (
    SELECT subscriber_id FROM billing
    EXCEPT
    SELECT subscriber_id FROM router
)
SELECT
    (SELECT COUNT(*) FROM union_all_set) AS n_union_all,
    (SELECT COUNT(*) FROM union_set) AS n_union,
    (SELECT COUNT(*) FROM intersect_set) AS n_intersect,
    (SELECT COUNT(*) FROM billing_only_set) AS n_billing_only;


-- name: q06_slow_billing_subscribers
WITH subscriber_billing AS (
    SELECT
        subscriber_id,
        COUNT(*) AS n_tickets,
        AVG(resolution_hours) AS avg_hours
    FROM tickets
    WHERE category = 'Billing'
      AND resolution_hours IS NOT NULL
    GROUP BY subscriber_id
),
above_overall_average AS (
    SELECT
        subscriber_id,
        n_tickets,
        avg_hours
    FROM subscriber_billing
    WHERE avg_hours > (
        SELECT AVG(resolution_hours)
        FROM tickets
        WHERE category = 'Billing'
          AND resolution_hours IS NOT NULL
    )
)
SELECT
    subscriber_id,
    n_tickets,
    avg_hours
FROM above_overall_average
ORDER BY avg_hours DESC, subscriber_id ASC
LIMIT 5;


-- name: q07_top_per_city
WITH city_rankings AS (
    SELECT
        city,
        subscriber_id,
        monthly_charges_inr,
        ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) AS row_num,
        RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS rnk,
        DENSE_RANK() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC
        ) AS dense_rnk,
        AVG(monthly_charges_inr) OVER (
            PARTITION BY city
        ) AS city_avg_charges_inr
    FROM subscribers
)
SELECT
    city,
    subscriber_id,
    monthly_charges_inr,
    row_num,
    rnk,
    dense_rnk,
    city_avg_charges_inr
FROM city_rankings
WHERE row_num <= 3
ORDER BY city ASC, row_num ASC;


-- name: q08_usage_trend
WITH usage_window AS (
    SELECT
        subscriber_id,
        month,
        data_gb,
        LAG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
        ) AS previous_month_gb,
        AVG(data_gb) OVER (
            PARTITION BY subscriber_id
            ORDER BY month
            ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
        ) AS usage_3m_avg_gb
    FROM monthly_usage
)
SELECT
    subscriber_id,
    data_gb AS usage_oct_gb,
    previous_month_gb AS usage_sep_gb,
    ROUND(
        100.0 * (data_gb - previous_month_gb)
        / NULLIF(previous_month_gb, 0),
        2
    ) AS usage_change_pct,
    ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
FROM usage_window
WHERE substr(month, 6, 2) = '10'
ORDER BY subscriber_id ASC;


-- name: q09_features
WITH ticket_stats AS (
    SELECT
        subscriber_id,
        COUNT(*) AS tickets_90d,
        AVG(resolution_hours) AS avg_resolution_hours
    FROM tickets
    GROUP BY subscriber_id
),
high_priority_stats AS (
    SELECT
        subscriber_id,
        COUNT(*) AS high_priority_tickets
    FROM tickets
    WHERE priority = 'High'
    GROUP BY subscriber_id
),
usage_metrics AS (
    SELECT
        subscriber_id,
        usage_change_pct,
        usage_3m_avg_gb
    FROM (
        SELECT
            subscriber_id,
            month,
            ROUND(
                100.0 * (
                    data_gb - LAG(data_gb) OVER (
                        PARTITION BY subscriber_id
                        ORDER BY month
                    )
                ) / NULLIF(
                    LAG(data_gb) OVER (
                        PARTITION BY subscriber_id
                        ORDER BY month
                    ),
                    0
                ),
                2
            ) AS usage_change_pct,
            ROUND(
                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ),
                2
            ) AS usage_3m_avg_gb
        FROM monthly_usage
    )
    WHERE substr(month, 6, 2) = '10'
)
SELECT
    s.subscriber_id,
    p.line,
    s.contract,
    s.tenure_months,
    s.monthly_charges_inr,
    s.support_calls_30d,
    s.autopay,
    ts.tickets_90d,
    ROUND(ts.avg_resolution_hours, 2) AS avg_resolution_hours,
    hp.high_priority_tickets,
    (
        SELECT u.usage_change_pct
        FROM usage_metrics AS u
        WHERE u.subscriber_id = s.subscriber_id
    ) AS usage_change_pct,
    (
        SELECT u.usage_3m_avg_gb
        FROM usage_metrics AS u
        WHERE u.subscriber_id = s.subscriber_id
    ) AS usage_3m_avg_gb,
    s.cancellation_reason,
    s.retention_offer_declined,
    s.churned
FROM subscribers AS s
INNER JOIN plans AS p
    ON s.plan_id = p.plan_id
LEFT JOIN ticket_stats AS ts
    ON s.subscriber_id = ts.subscriber_id
LEFT JOIN high_priority_stats AS hp
    ON s.subscriber_id = hp.subscriber_id
ORDER BY s.subscriber_id ASC;
