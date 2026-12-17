-- =====================================================================
-- Telecom Customer Churn Prediction System - PostgreSQL schema
-- Database: telecom_churn
--
-- Design: the original 21-column Kaggle file is split into three
-- normalized tables (customers, subscriptions, service_details) that share
-- the same primary key (customer_id, 1:1 relations). Model results are
-- written back into model_runs, churn_predictions and
-- live_customer_predictions, so data flows in both directions between
-- PostgreSQL and the machine learning model.
--
-- The script is idempotent: it can be run on an empty database or on a
-- database that already has these tables.
-- =====================================================================

-- 1. Customer demographic information --------------------------------
CREATE TABLE IF NOT EXISTS customers (
    customer_id     VARCHAR(20) PRIMARY KEY,
    gender          VARCHAR(10) NOT NULL CHECK (gender IN ('Female', 'Male')),
    senior_citizen  SMALLINT    NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner         VARCHAR(3)  NOT NULL CHECK (partner IN ('Yes', 'No')),
    dependents      VARCHAR(3)  NOT NULL CHECK (dependents IN ('Yes', 'No'))
);

-- 2. Contract, billing and target label -------------------------------
CREATE TABLE IF NOT EXISTS subscriptions (
    customer_id        VARCHAR(20) PRIMARY KEY
                       REFERENCES customers(customer_id) ON DELETE CASCADE,
    tenure_months      INTEGER       NOT NULL CHECK (tenure_months >= 0),
    contract_type      VARCHAR(30)   NOT NULL,
    paperless_billing  VARCHAR(3)    NOT NULL CHECK (paperless_billing IN ('Yes', 'No')),
    payment_method     VARCHAR(40)   NOT NULL,
    monthly_charges    NUMERIC(10,2) NOT NULL CHECK (monthly_charges >= 0),
    total_charges      NUMERIC(12,2) NOT NULL CHECK (total_charges >= 0),
    churn              VARCHAR(3)    NOT NULL CHECK (churn IN ('Yes', 'No'))
);

-- 3. Telecom services used by the customer -----------------------------
CREATE TABLE IF NOT EXISTS service_details (
    customer_id        VARCHAR(20) PRIMARY KEY
                       REFERENCES customers(customer_id) ON DELETE CASCADE,
    phone_service      VARCHAR(3)  NOT NULL,
    multiple_lines     VARCHAR(25) NOT NULL,
    internet_service   VARCHAR(20) NOT NULL,
    online_security    VARCHAR(25) NOT NULL,
    online_backup      VARCHAR(25) NOT NULL,
    device_protection  VARCHAR(25) NOT NULL,
    tech_support       VARCHAR(25) NOT NULL,
    streaming_tv       VARCHAR(25) NOT NULL,
    streaming_movies   VARCHAR(25) NOT NULL
);

-- 4. One row per training/evaluation run of a model ---------------------
CREATE TABLE IF NOT EXISTS model_runs (
    model_run_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    algorithm_name   VARCHAR(50)  NOT NULL,
    dataset_name     VARCHAR(100) NOT NULL,
    training_rows    INTEGER      NOT NULL,
    testing_rows     INTEGER      NOT NULL,
    accuracy         DOUBLE PRECISION NOT NULL,
    precision_score  DOUBLE PRECISION NOT NULL,
    recall_score     DOUBLE PRECISION NOT NULL,
    f1_score         DOUBLE PRECISION NOT NULL,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- Timing columns (added later; safe to run on an existing table).
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS data_fetch_seconds DOUBLE PRECISION;
ALTER TABLE model_runs ADD COLUMN IF NOT EXISTS training_seconds   DOUBLE PRECISION;

-- 5. Test-set predictions written back by the training script -----------
CREATE TABLE IF NOT EXISTS churn_predictions (
    prediction_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_id        VARCHAR(20) NOT NULL REFERENCES customers(customer_id),
    model_run_id       BIGINT      NOT NULL REFERENCES model_runs(model_run_id) ON DELETE CASCADE,
    predicted_churn    VARCHAR(3)  NOT NULL CHECK (predicted_churn IN ('Yes', 'No')),
    churn_probability  DOUBLE PRECISION NOT NULL
                       CHECK (churn_probability >= 0 AND churn_probability <= 1),
    actual_churn       VARCHAR(3)  NOT NULL CHECK (actual_churn IN ('Yes', 'No')),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (model_run_id, customer_id)
);

-- 6. Predictions for new customers submitted from the web interface ----
CREATE TABLE IF NOT EXISTS live_customer_predictions (
    prediction_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_run_id       BIGINT NOT NULL REFERENCES model_runs(model_run_id),
    model_name         VARCHAR(50) NOT NULL,
    gender             VARCHAR(10) NOT NULL,
    senior_citizen     SMALLINT    NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner            VARCHAR(3)  NOT NULL,
    dependents         VARCHAR(3)  NOT NULL,
    tenure_months      INTEGER     NOT NULL,
    contract_type      VARCHAR(30) NOT NULL,
    paperless_billing  VARCHAR(3)  NOT NULL,
    payment_method     VARCHAR(40) NOT NULL,
    monthly_charges    NUMERIC(10,2) NOT NULL,
    total_charges      NUMERIC(12,2) NOT NULL,
    phone_service      VARCHAR(3)  NOT NULL,
    multiple_lines     VARCHAR(25) NOT NULL,
    internet_service   VARCHAR(20) NOT NULL,
    online_security    VARCHAR(25) NOT NULL,
    online_backup      VARCHAR(25) NOT NULL,
    device_protection  VARCHAR(25) NOT NULL,
    tech_support       VARCHAR(25) NOT NULL,
    streaming_tv       VARCHAR(25) NOT NULL,
    streaming_movies   VARCHAR(25) NOT NULL,
    predicted_churn    VARCHAR(3)  NOT NULL CHECK (predicted_churn IN ('Yes', 'No')),
    churn_probability  DOUBLE PRECISION NOT NULL
                       CHECK (churn_probability >= 0 AND churn_probability <= 1),
    created_at         TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 7. Indexes ------------------------------------------------------------
-- Composite index used by the API for "high-risk customers of the latest
-- model run" (filter on model_run_id, sort by probability).
CREATE INDEX IF NOT EXISTS idx_predictions_run_probability
    ON churn_predictions (model_run_id, churn_probability DESC);

-- Latest run per algorithm (SELECT MAX(model_run_id) WHERE algorithm_name = ...).
CREATE INDEX IF NOT EXISTS idx_model_runs_algorithm
    ON model_runs (algorithm_name, model_run_id DESC);

-- Prediction register page (filter by model, newest first).
CREATE INDEX IF NOT EXISTS idx_live_predictions_model_time
    ON live_customer_predictions (model_name, created_at DESC);
