-- Training data query used by train_models.py and shown in the web interface.
-- Joins the three normalized tables back into one row per customer.
SELECT
    c.customer_id,
    c.gender,
    c.senior_citizen,
    c.partner,
    c.dependents,
    s.tenure_months,
    s.contract_type,
    s.paperless_billing,
    s.payment_method,
    s.monthly_charges,
    s.total_charges,
    s.churn,
    d.phone_service,
    d.multiple_lines,
    d.internet_service,
    d.online_security,
    d.online_backup,
    d.device_protection,
    d.tech_support,
    d.streaming_tv,
    d.streaming_movies
FROM customers AS c
JOIN subscriptions AS s ON c.customer_id = s.customer_id
JOIN service_details AS d ON c.customer_id = d.customer_id
ORDER BY c.customer_id;
