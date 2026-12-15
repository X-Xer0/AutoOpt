from datetime import UTC

from sqlalchemy import event
from sqlmodel import Session, create_engine

from .config import settings

connect_args: dict = {}
if "sqlite" in settings.database_url:
    connect_args["check_same_thread"] = False

engine = create_engine(
    settings.database_url,
    echo=False,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
    connect_args=connect_args,
)


@event.listens_for(engine, "connect")
def _sqlite_pragmas(dbapi_connection, _record):  # noqa: ANN001, ANN202
    # Enforce FKs and tolerate brief writer contention (API + worker threads).
    try:
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")  # self-hosted: API+worker concurrency
        cursor.close()
    except Exception:  # noqa: BLE001
        pass


@event.listens_for(Session, "before_flush")
def _touch_updated_at(session, _flush_context, _instances):  # noqa: ANN001, ANN202
    """Keep updated_at current on every ORM UPDATE (models only declare
    a default_factory, which fires at INSERT time only)."""
    from datetime import datetime

    now = datetime.now(UTC)
    for obj in session.dirty:
        table = getattr(obj, "__table__", None)
        if table is not None and "updated_at" in table.columns:
            setattr(obj, "updated_at", now)


def init_db():
    pass


def get_session():
    with Session(engine) as session:
        yield session
