from typing import Any

from .base import OptimizerPlugin, save_model_safetensors


class BaselinePlugin(OptimizerPlugin):
    plugin_id = "baseline"
    plugin_name = "Baseline"
    description = "No optimization applied (reference benchmark)"

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        return prepared_state["model"]

    def export(self, result: Any, output_dir: str) -> list[str]:
        result.eval()
        return save_model_safetensors(result, output_dir)
