from collections.abc import Generator

from sqlmodel import Session

from .db import engine


async def get_db() -> Generator[Session, None, None]:
    with Session(engine) as session:
        yield session
