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


def init_db():
    pass


def get_session():
    with Session(engine) as session:
        yield session
