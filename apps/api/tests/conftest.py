import os
import tempfile

# Must be set before importing the app (settings/engine are built at import).
_TMP = tempfile.mkdtemp(prefix="autoopt-api-test-")
os.environ.setdefault("DATABASE_URL", f"sqlite:///{_TMP}/test.db")
os.environ.setdefault("ARTIFACT_STORE_PATH", f"{_TMP}/artifacts")
os.environ.setdefault("HF_HOME", f"{_TMP}/hf_cache")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from sqlmodel import Session, SQLModel, select  # noqa: E402


@pytest.fixture(scope="session")
def client():
    from autoopt_api.db import engine
    from autoopt_api.main import app
    from autoopt_api.models import model as _models  # noqa: F401  (register tables)

    SQLModel.metadata.create_all(engine)
    with TestClient(app) as c:
        yield c


@pytest.fixture(autouse=True)
def _clean_db(client):
    from autoopt_api.db import engine
    from autoopt_api.models.model import (
        Artifact,
        CandidateRun,
        Dataset,
        HardwareProfile,
        Log,
        Metric,
        Model,
        OptimizationJob,
    )

    with Session(engine) as s:
        for tbl in (Artifact, Metric, Log, CandidateRun, OptimizationJob, Model, Dataset, HardwareProfile):
            for row in s.exec(select(tbl)).all():
                s.delete(row)
        s.commit()
    yield


@pytest.fixture(autouse=True)
def _no_dispatch(monkeypatch):
    """Never spawn threads/queues from job creation in tests."""
    from autoopt_api.routers import system

    monkeypatch.setattr(system, "_dispatch_job", lambda job_id: None)
