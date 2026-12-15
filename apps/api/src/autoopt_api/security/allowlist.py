"""Security: architecture allowlist (re-exports from ml-engine)."""

from autoopt_ml.security.model_allowlist import (
    ALLOWED_MODEL_TYPES,
    is_architecture_allowed,
)

__all__ = ["ALLOWED_MODEL_TYPES", "is_architecture_allowed"]
