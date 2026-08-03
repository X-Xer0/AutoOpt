import os
from logging.config import fileConfig

from sqlalchemy import engine_from_config, pool, create_engine
from sqlmodel import SQLModel
from alembic import context

from autoopt_api.models.model import (
    Model, Dataset, HardwareProfile, OptimizationJob,
    CandidateRun, OptimizationStep, Metric, Artifact, Log,
)

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = SQLModel.metadata

database_url = os.environ.get("DATABASE_URL", "sqlite:///./autoopt_dev.db")


def run_migrations_offline() -> None:
    context.configure(
        url=database_url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = create_engine(database_url)

    with connectable.connect() as connection:
        context.configure(
            connection=connection, target_metadata=target_metadata
        )
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
