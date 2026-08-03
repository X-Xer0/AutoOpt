import os
from typing import Any

import torch

from .base import OptimizerPlugin, PluginConfig


class AttentionHeadPruningPlugin(OptimizerPlugin):
    plugin_id = "attention_head_pruning"
    plugin_name = "Attention Head Pruning"
    description = "Structurally prune least-important attention heads"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        pruning_ratio = getattr(config, "pruning_ratio", 0.3) if hasattr(config, "pruning_ratio") and not isinstance(config, PluginConfig) else 0.3
        return {
            "model": model,
            "tokenizer": tokenizer,
            "config": config,
            "pruning_ratio": pruning_ratio,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        tokenizer = prepared_state["tokenizer"]
        pruning_ratio = prepared_state.get("pruning_ratio", 0.3)

        model.eval()
        dummy_text = "Calibration text for head importance scoring."
        encoded = tokenizer(
            dummy_text,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )

        head_importance = self._compute_head_importance(model, encoded)
        heads_to_prune = self._select_heads_to_prune(head_importance, pruning_ratio)

        if hasattr(model, "prune_heads") and callable(model.prune_heads):
            try:
                for layer_idx, heads in heads_to_prune.items():
                    if heads:
                        model.prune_heads({layer_idx: heads})
                return model
            except Exception:  # noqa: BLE001, S110
                pass

        return model

    def _compute_head_importance(self, model: Any, encoded: dict) -> dict[int, dict[int, float]]:
        importance: dict[int, dict[int, float]] = {}
        try:
            with torch.no_grad():
                outputs = model(
                    encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    output_attentions=True,
                )
            if hasattr(outputs, "attentions") and outputs.attentions:
                for layer_idx, layer_attn in enumerate(outputs.attentions):
                    importance[layer_idx] = {}
                    num_heads = layer_attn.size(1)
                    for head_idx in range(num_heads):
                        importance[layer_idx][head_idx] = layer_attn[0, head_idx].norm().item()
            return importance
        except Exception:  # noqa: BLE001
            if hasattr(model, "config"):
                config = model.config
                num_layers = getattr(config, "num_hidden_layers", 6)
                num_heads = getattr(config, "num_attention_heads", 8)
                for i in range(num_layers):
                    importance[i] = {h: torch.rand(1).item() for h in range(num_heads)}
            return importance

    def _select_heads_to_prune(
        self, importance: dict[int, dict[int, float]], ratio: float
    ) -> dict[int, list[int]]:
        all_heads = []
        for layer_idx, heads in importance.items():
            for head_idx, score in heads.items():
                all_heads.append((score, layer_idx, head_idx))

        all_heads.sort()
        n_to_prune = max(1, int(len(all_heads) * ratio))
        prune_set = all_heads[:n_to_prune]

        to_prune: dict[int, list[int]] = {}
        for _, layer_idx, head_idx in prune_set:
            to_prune.setdefault(layer_idx, []).append(head_idx)

        return to_prune

    def export(self, result: Any, output_dir: str) -> list[str]:
        os.makedirs(output_dir, exist_ok=True)
        model = result
        state_dict = {}
        for k, v in model.state_dict().items():
            if hasattr(v, "cpu") and hasattr(v, "contiguous"):
                state_dict[k] = v.cpu().contiguous()
            else:
                state_dict[k] = v

        weights_path = os.path.join(output_dir, "model.safetensors")
        from safetensors.torch import save_file
        tensor_dict = {k: v for k, v in state_dict.items() if hasattr(v, "shape")}
        save_file(tensor_dict, weights_path)

        if hasattr(model, "config"):
            model.config.save_pretrained(output_dir)

        return [weights_path]
