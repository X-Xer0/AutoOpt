from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class PluginConfig:
    max_train_samples: int = 1000
    num_epochs: int = 1
    batch_size: int = 8
    learning_rate: float = 2e-5
    random_seed: int = 42
    max_sequence_length: int = 128


class OptimizerPlugin(ABC):
    plugin_id: str = "base"
    plugin_name: str = "Base Plugin"
    description: str = ""

    def is_available(self) -> bool:
        return True

    @abstractmethod
    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        ...

    @abstractmethod
    def execute(self, prepared_state: dict[str, Any]) -> Any:
        ...

    @abstractmethod
    def export(self, result: Any, output_dir: str) -> list[str]:
        ...

    def cleanup(self, output_dir: str) -> None:
        import os
        import shutil
        if os.path.exists(output_dir):
            shutil.rmtree(output_dir, ignore_errors=True)
