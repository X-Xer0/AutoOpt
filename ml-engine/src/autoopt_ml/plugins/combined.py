from dataclasses import replace
from typing import Any

from .base import OptimizerPlugin, PluginConfig


class CombinedPipelinePlugin(OptimizerPlugin):
    plugin_id = "combined"
    plugin_name = "Combined Pipeline"
    description = "Composes multiple optimization techniques in sequence"

    def __init__(self, sub_plugins: list[OptimizerPlugin] | None = None):
        self.sub_plugins = sub_plugins or []

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {"model": model, "tokenizer": tokenizer, "config": config}

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        if not self.sub_plugins:
            raise RuntimeError(
                "combined: no sub-plugins configured; refusing identity 'pipeline'"
            )
        current_model = prepared_state["model"]
        tokenizer = prepared_state["tokenizer"]
        config: PluginConfig = prepared_state["config"]
        for plugin in self.sub_plugins:
            # Per-step params arrive via PluginConfig fields set by the
            # orchestrator's params->config builder; inherit the shared
            # training fields so sub-plugins see the same data.
            sub_config = replace(
                config,
                train_texts=config.train_texts,
                train_labels=config.train_labels,
            )
            prepared = plugin.prepare(current_model, tokenizer, sub_config)
            current_model = plugin.execute(prepared)
        return current_model

    def export(self, result: Any, output_dir: str) -> list[str]:
        # Delegate to the last sub-plugin's export format (e.g. ONNX steps
        # produce .onnx artifacts); fall back to its safetensors export.
        if self.sub_plugins:
            return self.sub_plugins[-1].export(result, output_dir)
        raise RuntimeError("combined: no sub-plugins configured for export")
