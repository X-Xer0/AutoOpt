import os

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    database_url: str = "sqlite:///./autoopt_dev.db"
    redis_url: str = "redis://localhost:6379/0"
    artifact_store_path: str = "./artifacts"
    max_upload_mb: int = 500
    experiment_max_wallclock_minutes_default: int = 30
    log_level: str = "INFO"
    cors_allowed_origins: str = "http://localhost:5173,http://localhost:3000"
    hf_home: str = "./hf_cache"
    worker_concurrency: int = 1
    # If set (AUTOOPT_API_KEY), every API route requires header
    # "X-API-Key: <key>". If unset, the API runs in open dev mode -- never
    # expose such an instance on a public network.
    autoopt_api_key: str = ""
    # Dev/demo fallback: when RQ enqueue fails, run the job on a daemon
    # thread in the API process. Mutually exclusive with the RQ path.
    allow_inprocess_fallback: bool = True
    # Demo only: benchmark a hardcoded tiny BERT instead of the job's
    # registered model. Off by default; jobs then load the real model.
    demo_tiny_bert: bool = False

    @property
    def cors_origins(self) -> list[str]:
        return [o.strip() for o in self.cors_allowed_origins.split(",") if o.strip()]

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
os.makedirs(settings.hf_home, exist_ok=True)
os.makedirs(settings.artifact_store_path, exist_ok=True)
