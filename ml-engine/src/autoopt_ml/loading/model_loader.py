from dataclasses import dataclass, field
from typing import Any

from huggingface_hub import hf_hub_download
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from ..security.model_allowlist import ALLOWED_MODEL_TYPES, is_architecture_allowed


@dataclass
class ModelMetadata:
    hf_model_id: str
    revision: str
    model_type: str
    architecture: str
    num_labels: int
    num_parameters: int
    label_map: dict[int, str]
    license: str | None = None
    requires_trust_remote_code: bool = False
    model: Any = field(repr=False, default=None)
    tokenizer: Any = field(repr=False, default=None)

    @property
    def id2label(self) -> dict[int, str]:
        return self.label_map

    @property
    def label2id(self) -> dict[str, int]:
        return {v: k for k, v in self.label_map.items()}


def load_model_metadata(
    hf_model_id: str,
    revision: str = "main",
    trust_remote_code: bool = False,
    load_weights: bool = True,
) -> ModelMetadata:
    """Load config (+ optionally weights/tokenizer) for an HF model.

    With load_weights=False (registration path) only the config is fetched;
    parameter counts are estimated from config geometry and the returned
    ``model`` is None. With load_weights=True a weights failure raises
    instead of returning success-shaped metadata with model=None.
    """
    if trust_remote_code:
        raise ValueError(
            "trust_remote_code=True is not allowed for security reasons. "
            "Please use a model that does not require custom code."
        )
    if hf_model_id.startswith(("/private/", "/home/", "/srv/", "/tmp/")) or ".." in hf_model_id.split("/"):
        raise ValueError(f"Invalid model id: {hf_model_id!r} (local paths are not accepted)")

    config = None
    model_type = "unknown"
    architectures: list[str] = []
    num_labels = 2

    try:
        config = AutoConfig.from_pretrained(
            hf_model_id,
            revision=revision,
            trust_remote_code=False,
        )
        model_type = config.model_type
        architectures = getattr(config, "architectures", [])
        num_labels = getattr(config, "num_labels", 2)
    except Exception:  # noqa: BLE001
        try:
            raw_config_path = hf_hub_download(
                repo_id=hf_model_id,
                filename="config.json",
                revision=revision,
            )
            import json
            with open(raw_config_path) as f:
                raw = json.load(f)
            model_type = raw.get("model_type", "unknown")
            architectures = raw.get("architectures", [])
            num_labels = raw.get("num_labels", 2)
        except Exception:  # noqa: BLE001, S110
            pass

    if not is_architecture_allowed(model_type):
        raise ValueError(
            f"Model type '{model_type}' is not in the allowed list. "
            f"Allowed types: {sorted(ALLOWED_MODEL_TYPES)}"
        )

    architecture = architectures[0] if architectures else "unknown"

    model = None
    if load_weights:
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                hf_model_id,
                revision=revision,
                trust_remote_code=False,
                use_safetensors=True,
            )
        except Exception as exc:
            raise ValueError(
                f"Could not load weights for model {hf_model_id!r} "
                f"(revision={revision!r}): {exc}"
            ) from exc

    if config and hasattr(config, "id2label") and config.id2label:
        try:
            label_map = {int(k): v for k, v in config.id2label.items()}
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Model {hf_model_id!r} has a malformed id2label: {exc}") from exc
    else:
        label_map = {i: f"LABEL_{i}" for i in range(num_labels)}

    if model is not None:
        num_parameters = sum(p.numel() for p in model.parameters())
    elif config is not None:
        # Rough geometry estimate (embeddings + per-layer blocks + classifier);
        # exact count is recomputed when weights are loaded for a job.
        hidden = int(getattr(config, "hidden_size", 0) or 0)
        layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        vocab = int(getattr(config, "vocab_size", 0) or 0)
        per_layer = 12 * hidden * hidden if hidden else 0
        num_parameters = vocab * hidden + layers * per_layer
    else:
        num_parameters = 0

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            hf_model_id,
            revision=revision,
            trust_remote_code=False,
        )
    except Exception:  # noqa: BLE001
        tokenizer = None

    return ModelMetadata(
        hf_model_id=hf_model_id,
        revision=revision,
        model_type=model_type,
        architecture=architecture,
        num_labels=len(label_map),
        num_parameters=num_parameters,
        label_map=label_map,
        license=None,
        model=model,
        tokenizer=tokenizer,
    )
