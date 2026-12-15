import secrets
from collections.abc import Generator

from fastapi import HTTPException, Request
from sqlmodel import Session

from .config import settings
from .db import engine


async def get_db() -> Generator[Session, None, None]:  # type: ignore[misc]
    with Session(engine) as session:
        yield session


def auth_enabled() -> bool:
    return bool(settings.autoopt_api_key)


def get_current_user(request: Request) -> str:
    """Shared-secret API-key auth.

    If AUTOOPT_API_KEY is set, every route except /health requires a
    matching X-API-Key header. If unset, the API runs in open dev mode
    (single shared "anonymous-dev" principal) -- never expose that
    mode on a public network.
    """
    if request.url.path.endswith("/health"):
        return "healthcheck"
    if not settings.autoopt_api_key:
        return "anonymous-dev"
    presented = request.headers.get("X-API-Key", "")
    if not secrets.compare_digest(presented, settings.autoopt_api_key):
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    return "api-key-user"


def check_owner(owner_id: str | None, current_user: str) -> None:
    """When auth is enabled, objects owned by someone else look absent (404)."""
    if auth_enabled() and owner_id is not None and owner_id != current_user:
        raise HTTPException(status_code=404, detail="Not found")
