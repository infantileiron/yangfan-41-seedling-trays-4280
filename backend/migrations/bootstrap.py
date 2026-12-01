"""Initial schema for a fresh Compose volume, plus additive columns."""
from sqlalchemy import inspect, text

from src.models.account import Account
from src.models.audit import Event
from src.models.dataset import Dataset
from src.models.model_version import ModelEvaluation, ModelPointer, ModelVersion
from src.models.review import Review
from src.models.run import Run

SCHEMA = (Account, Dataset, ModelVersion, ModelPointer, ModelEvaluation, Run, Review, Event)


def migrate(engine):
    tables = [model.__table__ for model in SCHEMA]
    Account.metadata.create_all(engine, tables=tables)
    # Existing volumes predating model versioning get the additive column.
    columns = {column["name"] for column in inspect(engine).get_columns("runs")}
    if "model_id" not in columns:
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE runs ADD COLUMN model_id VARCHAR(36)"))
            connection.execute(text("CREATE INDEX ix_runs_model_id ON runs (model_id)"))
