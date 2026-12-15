import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class PluginConfig:
    max_train_samples: int = 1000
    num_epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 2e-5
    random_seed: int = 42
    max_sequence_length: int = 128
    temperature: float = 4.0
    alpha: float = 0.5
    pruning_ratio: float = 0.3
    student_hf_id: str | None = None
    train_texts: list[str] | None = field(default=None)
    train_labels: list[int] | None = field(default=None)


def save_model_safetensors(
    model: Any, output_dir: str, filename: str = "model.safetensors"
) -> list[str]:
    """Save a model's state_dict as safetensors (+ config when available).

    Raises on non-tensor / device-resident entries instead of silently
    dropping them, and clones tensors so shared storage cannot corrupt
    the output file.
    """
    os.makedirs(output_dir, exist_ok=True)
    tensors: dict[str, Any] = {}
    for key, value in model.state_dict().items():
        if not hasattr(value, "shape"):
            raise TypeError(f"Non-tensor state_dict entry '{key}': {type(value)!r}")
        tensors[key] = value.detach().cpu().contiguous().clone()
    weights_path = os.path.join(output_dir, filename)
    from safetensors.torch import save_file

    save_file(tensors, weights_path, metadata={"format": "pt"})
    files = [weights_path]
    if hasattr(model, "config"):
        model.config.save_pretrained(output_dir)
        cfg = os.path.join(output_dir, "config.json")
        if os.path.exists(cfg):
            files.append(cfg)
    return files


class OptimizerPlugin(ABC):
    plugin_id: str = "base"
    plugin_name: str = "Base Plugin"
    description: str = ""

    def is_available(self) -> bool:
        return True

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {"model": model, "tokenizer": tokenizer, "config": config}

    @abstractmethod
    def execute(self, prepared_state: dict[str, Any]) -> Any:
        ...

    @abstractmethod
    def export(self, result: Any, output_dir: str) -> list[str]:
        ...

    def cleanup(self, output_dir: str) -> None:
        import shutil

        resolved = Path(output_dir).resolve()
        # Refuse to delete anything that is not a plausible temp/artifact dir.
        if resolved == Path("/").resolve() or len(resolved.parts) < 3:
            raise ValueError(f"Refusing to delete suspicious path: {output_dir}")
        if resolved.exists():
            shutil.rmtree(resolved, ignore_errors=True)
