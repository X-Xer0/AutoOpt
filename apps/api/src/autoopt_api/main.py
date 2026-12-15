from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .db import init_db
from .deps import get_current_user
from .routers.system import router as api_router


def create_app() -> FastAPI:
    app = FastAPI(
        title="AutoOpt API",
        version="0.1.0",
        docs_url="/docs",
        openapi_url="/openapi.json",
    )

    from .config import settings as _settings

    _origins = _settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_credentials="*" not in _origins,
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    app.include_router(
        api_router, prefix="/api/v1", dependencies=[Depends(get_current_user)]
    )

    @app.on_event("startup")
    def on_startup():
        init_db()
        _ensure_hardware_profile_safe()

    return app


def _ensure_hardware_profile_safe():
    try:
        import platform

        from autoopt_ml.benchmark.system_probe import probe_system
        from sqlmodel import Session, select

        from .db import engine
        from .models.model import HardwareProfile

        with Session(engine) as session:
            existing = session.exec(select(HardwareProfile).limit(1)).first()
            if not existing:
                caps = probe_system()
                hw = HardwareProfile(
                    name="Local CPU (auto-detected)",
                    cpu_model=platform.processor() or caps.get("cpu_model", "unknown"),
                    cpu_cores=caps.get("cpu_cores", 1),
                    ram_mb=caps.get("ram_mb", 1024),
                    has_gpu=caps.get("cuda_available", False),
                    gpu_model=caps.get("gpu_model"),
                    vram_mb=None,
                    is_auto_detected=True,
                )
                session.add(hw)
                session.commit()
    except Exception:  # noqa: BLE001
        pass


app = create_app()
