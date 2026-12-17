import json
import os
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from flask import Flask
from flask.views import MethodView
from flask_smorest import Api, Blueprint, abort
from marshmallow import Schema, fields, validate
from sqlalchemy import create_engine, text
from sqlalchemy.engine import URL
from sqlalchemy.exc import SQLAlchemyError


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_DIR / "models"
load_dotenv(PROJECT_DIR / ".env")

ALLOWED_MODELS = ["Logistic Regression", "Random Forest"]
FEATURE_COLUMNS = [
    "gender", "senior_citizen", "partner", "dependents",
    "tenure_months", "contract_type", "paperless_billing",
    "payment_method", "monthly_charges", "total_charges",
    "phone_service", "multiple_lines", "internet_service",
    "online_security", "online_backup", "device_protection",
    "tech_support", "streaming_tv", "streaming_movies",
]


@lru_cache(maxsize=1)
def get_engine():
    required = ["DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "DB_PASSWORD"]
    missing = [key for key in required if not os.getenv(key)]
    if missing:
        raise ValueError(f"Missing database settings: {', '.join(missing)}")

    url = URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASSWORD"),
        host=os.getenv("DB_HOST"),
        port=int(os.getenv("DB_PORT")),
        database=os.getenv("DB_NAME"),
    )
    return create_engine(url, pool_pre_ping=True)


@lru_cache(maxsize=2)
def load_model(model_name):
    filenames = {
        "Logistic Regression": "logistic_regression.joblib",
        "Random Forest": "random_forest.joblib",
    }
    if model_name not in filenames:
        raise ValueError("Unsupported model.")

    path = MODELS_DIR / filenames[model_name]
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    return joblib.load(path)


# ---------------------------------------------------------
# Flask and OpenAPI configuration
# ---------------------------------------------------------
app = Flask(__name__)
app.config.update({
    "API_TITLE": "Telecom Churn Prediction API",
    "API_VERSION": "1.0.0",
    "OPENAPI_VERSION": "3.0.3",
    "OPENAPI_URL_PREFIX": "/api-docs",
    "OPENAPI_SWAGGER_UI_PATH": "/swagger-ui",
    "OPENAPI_SWAGGER_UI_URL": "https://cdn.jsdelivr.net/npm/swagger-ui-dist/",
})
api = Api(app)
bp = Blueprint(
    "System",
    __name__,
    url_prefix="/api",
    description="Telecom customer churn prediction endpoints",
)


# ---------------------------------------------------------
# Schemas
# ---------------------------------------------------------
class HealthResponseSchema(Schema):
    status = fields.String()
    database = fields.String()


class ModelQuerySchema(Schema):
    model_name = fields.String(
        load_default="Logistic Regression",
        validate=validate.OneOf(ALLOWED_MODELS),
    )


class HighRiskQuerySchema(ModelQuerySchema):
    min_probability = fields.Float(
        load_default=0.70,
        validate=validate.Range(min=0, max=1),
    )
    limit = fields.Integer(
        load_default=20,
        validate=validate.Range(min=1, max=100),
    )


class HistoryQuerySchema(Schema):
    model_name = fields.String(
        load_default="All",
        validate=validate.OneOf(["All"] + ALLOWED_MODELS),
    )
    limit = fields.Integer(
        load_default=100,
        validate=validate.Range(min=1, max=500),
    )


class HighRiskSummaryQuerySchema(ModelQuerySchema):
    min_probability = fields.Float(
        load_default=0.70,
        validate=validate.Range(min=0, max=1),
    )


class HighRiskSummarySchema(Schema):
    model_run_id = fields.Integer()
    model_name = fields.String()
    minimum_probability = fields.Float()
    matching_count = fields.Integer()
    high_risk_count = fields.Integer()
    test_prediction_count = fields.Integer()


class CustomerPredictionRequestSchema(Schema):
    model_name = fields.String(
        load_default="Logistic Regression",
        validate=validate.OneOf(ALLOWED_MODELS),
    )
    gender = fields.String(required=True, validate=validate.OneOf(["Female", "Male"]))
    senior_citizen = fields.Integer(required=True, validate=validate.OneOf([0, 1]))
    partner = fields.String(required=True, validate=validate.OneOf(["Yes", "No"]))
    dependents = fields.String(required=True, validate=validate.OneOf(["Yes", "No"]))
    tenure_months = fields.Integer(required=True, validate=validate.Range(min=0, max=72))
    contract_type = fields.String(required=True, validate=validate.OneOf(["Month-to-month", "One year", "Two year"]))
    paperless_billing = fields.String(required=True, validate=validate.OneOf(["Yes", "No"]))
    payment_method = fields.String(required=True, validate=validate.OneOf([
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]))
    monthly_charges = fields.Float(required=True, validate=validate.Range(min=0))
    total_charges = fields.Float(required=True, validate=validate.Range(min=0))
    phone_service = fields.String(required=True, validate=validate.OneOf(["Yes", "No"]))
    multiple_lines = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No phone service"]))
    internet_service = fields.String(required=True, validate=validate.OneOf(["DSL", "Fiber optic", "No"]))
    online_security = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))
    online_backup = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))
    device_protection = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))
    tech_support = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))
    streaming_tv = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))
    streaming_movies = fields.String(required=True, validate=validate.OneOf(["Yes", "No", "No internet service"]))


class ModelMetricSchema(Schema):
    model_run_id = fields.Integer()
    algorithm_name = fields.String()
    training_rows = fields.Integer()
    testing_rows = fields.Integer()
    accuracy = fields.Float()
    precision_score = fields.Float()
    recall_score = fields.Float()
    f1_score = fields.Float()
    data_fetch_seconds = fields.Float(allow_none=True)
    training_seconds = fields.Float(allow_none=True)
    created_at = fields.DateTime(allow_none=True)


class ModelSummarySchema(ModelMetricSchema):
    prediction_count = fields.Integer()
    predicted_churn_count = fields.Integer()
    actual_churn_count = fields.Integer()
    true_positive_count = fields.Integer()
    true_negative_count = fields.Integer()
    false_positive_count = fields.Integer()
    false_negative_count = fields.Integer()
    avg_churn_probability = fields.Float()


class HighRiskCustomerSchema(Schema):
    customer_id = fields.String()
    gender = fields.String(allow_none=True)
    tenure_months = fields.Integer(allow_none=True)
    contract_type = fields.String(allow_none=True)
    monthly_charges = fields.Float(allow_none=True)
    predicted_churn = fields.String()
    churn_probability = fields.Float()
    actual_churn = fields.String(allow_none=True)
    model_name = fields.String()


class CustomerPredictionResponseSchema(Schema):
    prediction_id = fields.Integer()
    model_run_id = fields.Integer()
    model_name = fields.String()
    predicted_churn = fields.String()
    churn_probability = fields.Float()
    risk_level = fields.String()
    created_at = fields.DateTime()


class PredictionHistoryItemSchema(Schema):
    prediction_id = fields.Integer()
    model_name = fields.String()
    predicted_churn = fields.String()
    churn_probability = fields.Float()
    risk_level = fields.String()
    tenure_months = fields.Integer()
    contract_type = fields.String()
    monthly_charges = fields.Float()
    created_at = fields.DateTime()


# ---------------------------------------------------------
# Live prediction table
# ---------------------------------------------------------
CREATE_LIVE_TABLE = text("""
CREATE TABLE IF NOT EXISTS live_customer_predictions (
    prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_run_id BIGINT NOT NULL REFERENCES model_runs(model_run_id),
    model_name VARCHAR(50) NOT NULL,
    gender VARCHAR(10) NOT NULL,
    senior_citizen SMALLINT NOT NULL CHECK (senior_citizen IN (0, 1)),
    partner VARCHAR(3) NOT NULL,
    dependents VARCHAR(3) NOT NULL,
    tenure_months INTEGER NOT NULL,
    contract_type VARCHAR(30) NOT NULL,
    paperless_billing VARCHAR(3) NOT NULL,
    payment_method VARCHAR(40) NOT NULL,
    monthly_charges NUMERIC(10, 2) NOT NULL,
    total_charges NUMERIC(12, 2) NOT NULL,
    phone_service VARCHAR(3) NOT NULL,
    multiple_lines VARCHAR(25) NOT NULL,
    internet_service VARCHAR(20) NOT NULL,
    online_security VARCHAR(25) NOT NULL,
    online_backup VARCHAR(25) NOT NULL,
    device_protection VARCHAR(25) NOT NULL,
    tech_support VARCHAR(25) NOT NULL,
    streaming_tv VARCHAR(25) NOT NULL,
    streaming_movies VARCHAR(25) NOT NULL,
    predicted_churn VARCHAR(3) NOT NULL CHECK (predicted_churn IN ('Yes', 'No')),
    churn_probability DOUBLE PRECISION NOT NULL CHECK (churn_probability >= 0 AND churn_probability <= 1),
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);
""")


def ensure_live_table():
    """Create the live prediction table once at start-up if it is missing."""
    try:
        with get_engine().begin() as connection:
            connection.execute(CREATE_LIVE_TABLE)
    except (SQLAlchemyError, ValueError):
        app.logger.warning("Live prediction table could not be checked at start-up.")


ensure_live_table()


# ---------------------------------------------------------
# Endpoints
# ---------------------------------------------------------
@bp.route("/health")
class HealthResource(MethodView):
    @bp.response(200, HealthResponseSchema)
    def get(self):
        """Check API and database availability."""
        try:
            with get_engine().connect() as connection:
                name = connection.execute(text("SELECT current_database()")).scalar_one()
            return {"status": "healthy", "database": name}
        except (SQLAlchemyError, ValueError):
            app.logger.exception("Health check failed.")
            abort(503, message="Database connection is unavailable.")


@bp.route("/models")
class ModelMetricsResource(MethodView):
    @bp.response(200, ModelMetricSchema(many=True))
    def get(self):
        """Return the latest evaluation run for each model."""
        query = text("""
            SELECT DISTINCT ON (algorithm_name)
                model_run_id, algorithm_name, training_rows, testing_rows,
                accuracy, precision_score, recall_score, f1_score,
                data_fetch_seconds, training_seconds, created_at
            FROM model_runs
            ORDER BY algorithm_name, model_run_id DESC;
        """)
        try:
            with get_engine().connect() as connection:
                rows = connection.execute(query).mappings().all()
            return [dict(row) for row in rows]
        except SQLAlchemyError:
            app.logger.exception("Could not retrieve model metrics.")
            abort(500, message="Could not retrieve model metrics.")


@bp.route("/models/summary")
class ModelSummaryResource(MethodView):
    @bp.arguments(ModelQuerySchema, location="query")
    @bp.response(200, ModelSummarySchema)
    def get(self, args):
        """Return evaluation statistics for the latest model run."""
        query = text("""
            SELECT
                mr.model_run_id, mr.algorithm_name, mr.training_rows, mr.testing_rows,
                mr.accuracy, mr.precision_score, mr.recall_score, mr.f1_score,
                mr.data_fetch_seconds, mr.training_seconds, mr.created_at,
                COUNT(cp.prediction_id)::INTEGER AS prediction_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.predicted_churn = 'Yes')::INTEGER AS predicted_churn_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.actual_churn = 'Yes')::INTEGER AS actual_churn_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.predicted_churn = 'Yes' AND cp.actual_churn = 'Yes')::INTEGER AS true_positive_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.predicted_churn = 'No' AND cp.actual_churn = 'No')::INTEGER AS true_negative_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.predicted_churn = 'Yes' AND cp.actual_churn = 'No')::INTEGER AS false_positive_count,
                COUNT(cp.prediction_id) FILTER (WHERE cp.predicted_churn = 'No' AND cp.actual_churn = 'Yes')::INTEGER AS false_negative_count,
                COALESCE(AVG(cp.churn_probability), 0)::FLOAT AS avg_churn_probability
            FROM model_runs mr
            LEFT JOIN churn_predictions cp ON cp.model_run_id = mr.model_run_id
            WHERE mr.model_run_id = (
                SELECT MAX(model_run_id) FROM model_runs WHERE algorithm_name = :model_name
            )
            GROUP BY mr.model_run_id;
        """)
        try:
            with get_engine().connect() as connection:
                row = connection.execute(query, args).mappings().one_or_none()
            if row is None:
                abort(404, message="No results found for this model.")
            return dict(row)
        except SQLAlchemyError:
            app.logger.exception("Could not retrieve model summary.")
            abort(500, message="Could not retrieve model summary.")


@bp.route("/customers/high-risk")
class HighRiskCustomersResource(MethodView):
    @bp.arguments(HighRiskQuerySchema, location="query")
    @bp.response(200, HighRiskCustomerSchema(many=True))
    def get(self, args):
        """Retrieve high-risk customers from the latest model run."""
        query = text("""
            SELECT cp.customer_id, c.gender, s.tenure_months, s.contract_type,
                   s.monthly_charges, cp.predicted_churn, cp.churn_probability,
                   cp.actual_churn, mr.algorithm_name AS model_name
            FROM churn_predictions cp
            JOIN model_runs mr ON cp.model_run_id = mr.model_run_id
            JOIN customers c ON cp.customer_id = c.customer_id
            JOIN subscriptions s ON cp.customer_id = s.customer_id
            WHERE mr.model_run_id = (
                SELECT MAX(model_run_id) FROM model_runs WHERE algorithm_name = :model_name
            )
            AND cp.churn_probability >= :min_probability
            ORDER BY cp.churn_probability DESC, cp.customer_id ASC
            LIMIT :limit;
        """)
        try:
            with get_engine().connect() as connection:
                rows = connection.execute(query, args).mappings().all()
            return [dict(row) for row in rows]
        except SQLAlchemyError:
            app.logger.exception("Could not retrieve high-risk customers.")
            abort(500, message="Could not retrieve high-risk customers.")


@bp.route("/customers/high-risk/summary")
class HighRiskCustomersSummaryResource(MethodView):
    @bp.arguments(HighRiskSummaryQuerySchema, location="query")
    @bp.response(200, HighRiskSummarySchema)
    def get(self, args):
        """Return full test-set counts for the selected probability threshold."""
        query = text("""
            SELECT
                mr.model_run_id,
                mr.algorithm_name AS model_name,
                CAST(:min_probability AS FLOAT) AS minimum_probability,
                COUNT(cp.prediction_id) FILTER (
                    WHERE cp.churn_probability >= :min_probability
                )::INTEGER AS matching_count,
                COUNT(cp.prediction_id) FILTER (
                    WHERE cp.churn_probability >= 0.70
                )::INTEGER AS high_risk_count,
                COUNT(cp.prediction_id)::INTEGER AS test_prediction_count
            FROM model_runs mr
            LEFT JOIN churn_predictions cp ON cp.model_run_id = mr.model_run_id
            WHERE mr.model_run_id = (
                SELECT MAX(model_run_id)
                FROM model_runs
                WHERE algorithm_name = :model_name
            )
            GROUP BY mr.model_run_id;
        """)
        try:
            with get_engine().connect() as connection:
                row = connection.execute(query, args).mappings().one_or_none()
            if row is None:
                abort(404, message="No results found for this model.")
            return dict(row)
        except SQLAlchemyError:
            app.logger.exception("Could not retrieve high-risk customer counts.")
            abort(500, message="Could not retrieve high-risk customer counts.")


@bp.route("/predict")
class CustomerPredictionResource(MethodView):
    @bp.arguments(CustomerPredictionRequestSchema)
    @bp.response(201, CustomerPredictionResponseSchema)
    def post(self, customer_data):
        """Predict churn for a new customer and save the result."""
        model_name = customer_data["model_name"]
        try:
            model = load_model(model_name)
        except FileNotFoundError:
            abort(503, message="The selected trained model is unavailable.")
        except Exception:
            app.logger.exception("Could not load trained model.")
            abort(500, message="Could not load the trained model.")

        features = pd.DataFrame(
            [{column: customer_data[column] for column in FEATURE_COLUMNS}],
            columns=FEATURE_COLUMNS,
        )
        try:
            prediction = str(model.predict(features)[0])
            yes_index = list(model.classes_).index("Yes")
            probability = float(model.predict_proba(features)[0][yes_index])
        except Exception:
            app.logger.exception("Model prediction failed.")
            abort(500, message="Could not generate customer prediction.")

        risk_level = "High" if probability >= 0.70 else "Medium" if probability >= 0.40 else "Low"
        insert_query = text("""
            INSERT INTO live_customer_predictions (
                model_run_id, model_name, gender, senior_citizen, partner, dependents,
                tenure_months, contract_type, paperless_billing, payment_method,
                monthly_charges, total_charges, phone_service, multiple_lines,
                internet_service, online_security, online_backup, device_protection,
                tech_support, streaming_tv, streaming_movies, predicted_churn, churn_probability
            ) VALUES (
                :model_run_id, :model_name, :gender, :senior_citizen, :partner, :dependents,
                :tenure_months, :contract_type, :paperless_billing, :payment_method,
                :monthly_charges, :total_charges, :phone_service, :multiple_lines,
                :internet_service, :online_security, :online_backup, :device_protection,
                :tech_support, :streaming_tv, :streaming_movies, :predicted_churn, :churn_probability
            ) RETURNING prediction_id, created_at;
        """)

        try:
            with get_engine().begin() as connection:
                model_run_id = connection.execute(
                    text("SELECT MAX(model_run_id) FROM model_runs WHERE algorithm_name = :name"),
                    {"name": model_name},
                ).scalar_one_or_none()
                if model_run_id is None:
                    abort(404, message="No database model run found.")

                values = {key: customer_data[key] for key in FEATURE_COLUMNS}
                values.update({
                    "model_run_id": model_run_id,
                    "model_name": model_name,
                    "predicted_churn": prediction,
                    "churn_probability": probability,
                })
                saved = connection.execute(insert_query, values).mappings().one()

            return {
                "prediction_id": saved["prediction_id"],
                "model_run_id": model_run_id,
                "model_name": model_name,
                "predicted_churn": prediction,
                "churn_probability": round(probability, 6),
                "risk_level": risk_level,
                "created_at": saved["created_at"],
            }
        except SQLAlchemyError:
            app.logger.exception("Could not save live prediction.")
            abort(500, message="Prediction could not be saved to the database.")


@bp.route("/predictions/history")
class PredictionHistoryResource(MethodView):
    @bp.arguments(HistoryQuerySchema, location="query")
    @bp.response(200, PredictionHistoryItemSchema(many=True))
    def get(self, args):
        """Return saved predictions for newly submitted customers."""
        query = text("""
            SELECT
                prediction_id,
                model_name,
                predicted_churn,
                churn_probability,
                CASE
                    WHEN churn_probability >= 0.70 THEN 'High'
                    WHEN churn_probability >= 0.40 THEN 'Medium'
                    ELSE 'Low'
                END AS risk_level,
                tenure_months,
                contract_type,
                monthly_charges,
                created_at
            FROM live_customer_predictions
            WHERE (:model_name = 'All' OR model_name = :model_name)
            ORDER BY created_at DESC, prediction_id DESC
            LIMIT :limit;
        """)
        try:
            with get_engine().connect() as connection:
                rows = connection.execute(query, args).mappings().all()
            return [dict(row) for row in rows]
        except SQLAlchemyError:
            app.logger.exception("Could not retrieve prediction history.")
            abort(500, message="Could not retrieve prediction history.")


# ---------------------------------------------------------
# Database structure and benchmark (used by the "Database & pipeline" page)
# ---------------------------------------------------------
PROJECT_TABLES = [
    ("customers", "Customer demographics"),
    ("subscriptions", "Contract, billing and churn label"),
    ("service_details", "Telecom services"),
    ("model_runs", "Model metrics per training run"),
    ("churn_predictions", "Test-set predictions written back by training"),
    ("live_customer_predictions", "Predictions for new customers from the UI"),
]
SQL_DIR = PROJECT_DIR / "sql"


@bp.route("/database/overview")
class DatabaseOverviewResource(MethodView):
    def get(self):
        """Return tables, row counts, indexes and the training SQL query."""
        tables = []
        try:
            with get_engine().connect() as connection:
                for name, description in PROJECT_TABLES:
                    exists = connection.execute(
                        text("SELECT to_regclass(:name) IS NOT NULL"), {"name": f"public.{name}"}
                    ).scalar_one()
                    if not exists:
                        continue
                    # Table names come from the fixed list above, never from the request.
                    rows = connection.execute(text(f"SELECT COUNT(*) FROM {name}")).scalar_one()
                    columns = connection.execute(text("""
                        SELECT column_name, data_type
                        FROM information_schema.columns
                        WHERE table_schema = 'public' AND table_name = :name
                        ORDER BY ordinal_position
                    """), {"name": name}).all()
                    tables.append({
                        "table_name": name,
                        "description": description,
                        "row_count": int(rows),
                        "columns": [{"name": c, "type": t} for c, t in columns],
                    })
                indexes = connection.execute(text("""
                    SELECT tablename, indexname, indexdef
                    FROM pg_indexes
                    WHERE schemaname = 'public'
                    ORDER BY tablename, indexname
                """)).mappings().all()
        except SQLAlchemyError:
            app.logger.exception("Could not read database structure.")
            abort(500, message="Could not read database structure.")

        query_path = SQL_DIR / "training_query.sql"
        return {
            "tables": tables,
            "indexes": [dict(row) for row in indexes],
            "training_query": query_path.read_text(encoding="utf-8") if query_path.exists() else "",
        }


@bp.route("/benchmark")
class BenchmarkResource(MethodView):
    def get(self):
        """Return the latest data-structure benchmark (results/benchmark.json)."""
        path = PROJECT_DIR / "results" / "benchmark.json"
        if not path.exists():
            return {"available": False}
        with open(path, encoding="utf-8") as file:
            data = json.load(file)
        data["available"] = True
        return data


api.register_blueprint(bp)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
