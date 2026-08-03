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

    r2_endpoint_url: str = ""
    r2_access_key: str = ""
    r2_secret_key: str = ""
    r2_bucket: str = ""

    @property
    def use_s3(self) -> bool:
        return bool(self.r2_endpoint_url and self.r2_access_key and self.r2_bucket)

    @property
    def is_postgres(self) -> bool:
        return self.database_url.startswith("postgresql")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}


settings = Settings()
os.makedirs(settings.hf_home, exist_ok=True)
if not settings.use_s3:
    os.makedirs(settings.artifact_store_path, exist_ok=True)
