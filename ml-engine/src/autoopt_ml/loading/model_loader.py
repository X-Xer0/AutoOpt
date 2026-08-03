from dataclasses import dataclass, field
from typing import Any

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
) -> ModelMetadata:
    if trust_remote_code:
        raise ValueError(
            "trust_remote_code=True is not allowed for security reasons. "
            "Please use a model that does not require custom code."
        )

    config = AutoConfig.from_pretrained(
        hf_model_id,
        revision=revision,
        trust_remote_code=False,
    )

    model_type = config.model_type
    if not is_architecture_allowed(model_type):
        raise ValueError(
            f"Model type '{model_type}' is not in the allowed list. "
            f"Allowed types: {sorted(ALLOWED_MODEL_TYPES)}"
        )

    architectures = getattr(config, "architectures", [])
    if not any("ForSequenceClassification" in a for a in architectures):
        raise ValueError(
            f"Model architectures {architectures} do not include a "
            "sequence classification variant"
        )

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_model_id,
        revision=revision,
        trust_remote_code=False,
        use_safetensors=True,
    )

    if hasattr(config, "id2label") and config.id2label:
        label_map = {int(k): v for k, v in config.id2label.items()}
    else:
        num_labels = getattr(config, "num_labels", 2)
        label_map = {i: f"LABEL_{i}" for i in range(num_labels)}

    num_parameters = sum(p.numel() for p in model.parameters())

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
        architecture=architectures[0] if architectures else "unknown",
        num_labels=len(label_map),
        num_parameters=num_parameters,
        label_map=label_map,
        license=None,
        model=model,
        tokenizer=tokenizer,
    )
