"""Structural attention-head pruning for BERT-family encoders.

Scores heads by mean attention-output norm over a calibration set, drops
the weakest heads **uniformly across layers**, and physically slices the
Q/K/V projections and output projection. The exported artifact is an
ONNX graph with the sliced shapes (genuinely smaller and loadable);
safetensors+config cannot represent pruned heads because HF derives
head_dim from hidden_size/num_heads. Architectures without the expected
BERT-style attention layout fail loudly instead of silently no-oping.
"""

from typing import Any

import torch
from torch import nn

from .base import OptimizerPlugin, PluginConfig


def _encoder_layers(model: Any) -> list[Any]:
    candidates = [
        getattr(getattr(model, "bert", None), "encoder", None),
        getattr(getattr(model, "roberta", None), "encoder", None),
        getattr(model, "encoder", None),
        getattr(getattr(model, "distilbert", None), "transformer", None),
        getattr(model, "transformer", None),
    ]
    for enc in candidates:
        if enc is not None and hasattr(enc, "layer"):
            return list(enc.layer)
    raise RuntimeError(
        "attention_head_pruning: unsupported architecture for structural "
        "pruning (expected a BERT/RoBERTa/DistilBERT-style encoder)"
    )


def _slice_linear_rows(linear: nn.Linear, keep_idx: torch.Tensor) -> None:
    linear.weight = nn.Parameter(linear.weight.data[keep_idx].contiguous())
    if linear.bias is not None:
        linear.bias = nn.Parameter(linear.bias.data[keep_idx].contiguous())
    linear.out_features = len(keep_idx)


def _slice_linear_cols(linear: nn.Linear, keep_idx: torch.Tensor) -> None:
    linear.weight = nn.Parameter(linear.weight.data[:, keep_idx].contiguous())
    linear.in_features = len(keep_idx)


class AttentionHeadPruningPlugin(OptimizerPlugin):
    plugin_id = "attention_head_pruning"
    plugin_name = "Attention Head Pruning"
    description = "Structurally prune least-important attention heads"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {"model": model, "tokenizer": tokenizer, "config": config}

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        model = prepared_state["model"]
        tokenizer = prepared_state["tokenizer"]
        config: PluginConfig = prepared_state["config"]

        texts = config.train_texts or []
        if not texts:
            raise RuntimeError(
                "attention_head_pruning requires calibration texts "
                "(PluginConfig.train_texts); refusing to score heads on "
                "a single placeholder sentence"
            )
        ratio = config.pruning_ratio
        if not (0.0 < ratio < 1.0):
            raise RuntimeError(f"pruning_ratio must be in (0, 1), got {ratio}")

        layers = _encoder_layers(model)
        importance = self._compute_head_importance(model, tokenizer, texts, config)
        if not importance:
            raise RuntimeError("attention_head_pruning: could not score head importance")

        for layer_idx, layer in enumerate(layers):
            scores = importance.get(layer_idx, {})
            if not scores:
                raise RuntimeError(f"attention_head_pruning: no scores for layer {layer_idx}")
            num_heads = len(scores)
            n_prune = int(num_heads * ratio)
            if ratio > 0 and n_prune == 0 and num_heads > 1:
                n_prune = 1
            kept = num_heads - n_prune
            if kept < 1:
                raise RuntimeError(
                    "attention_head_pruning: pruning_ratio would remove every head"
                )
            heads_sorted = sorted(scores, key=lambda h: scores[h])
            prune_heads = set(heads_sorted[:n_prune])
            keep_heads = [h for h in range(num_heads) if h not in prune_heads]
            self._slice_layer_attention(layer, keep_heads, num_heads)
            if layer_idx == 0:
                model.config.num_attention_heads = kept
        return model

    def _compute_head_importance(
        self, model: Any, tokenizer: Any, texts: list[str], config: PluginConfig
    ) -> dict[int, dict[int, float]]:
        model.eval()
        encoded = tokenizer(
            list(texts)[:64],
            padding="max_length",
            truncation=True,
            max_length=config.max_sequence_length,
            return_tensors="pt",
        )
        # Stash a dummy batch so export() can ONNX-export the sliced graph.
        model._autoopt_dummy_inputs = (
            encoded["input_ids"][:1].clone(),
            encoded["attention_mask"][:1].clone(),
        )
        # sdpa attention cannot return attentions; force eager temporarily.
        prev_impl = getattr(model.config, "_attn_implementation", None)
        try:
            if prev_impl != "eager":
                model.config._attn_implementation = "eager"
            with torch.no_grad():
                outputs = model(
                    encoded["input_ids"],
                    attention_mask=encoded["attention_mask"],
                    output_attentions=True,
                )
        finally:
            if prev_impl is not None:
                model.config._attn_implementation = prev_impl
        attentions = getattr(outputs, "attentions", None)
        if not attentions:
            raise RuntimeError(
                "attention_head_pruning: model returned no attentions "
                "(output_attentions unsupported)"
            )
        importance: dict[int, dict[int, float]] = {}
        for layer_idx, layer_attn in enumerate(attentions):
            # layer_attn: [batch, heads, seq, seq]; score = mean L2 norm.
            per_head = layer_attn.float().norm(dim=(-1, -2)).mean(dim=0)
            importance[layer_idx] = {
                h: float(per_head[h].item()) for h in range(per_head.size(0))
            }
        return importance

    def _slice_layer_attention(
        self, layer: Any, keep_heads: list[int], num_heads: int
    ) -> None:
        attn = layer.attention
        # BERT/RoBERTa layout: attn.self.{query,key,value}, attn.output.dense
        self_attn = getattr(attn, "self", None)
        if self_attn is not None and hasattr(self_attn, "query"):
            head_dim = self_attn.query.weight.shape[0] // num_heads
            keep_idx = torch.tensor(
                [h * head_dim + d for h in keep_heads for d in range(head_dim)],
                dtype=torch.long,
            )
            _slice_linear_rows(self_attn.query, keep_idx)
            _slice_linear_rows(self_attn.key, keep_idx)
            _slice_linear_rows(self_attn.value, keep_idx)
            _slice_linear_cols(attn.output.dense, keep_idx)
            self_attn.num_attention_heads = len(keep_heads)
            self_attn.all_head_size = len(keep_heads) * head_dim
            return
        # DistilBERT layout: attn.{q_lin,k_lin,v_lin}, attn.out_lin
        if hasattr(attn, "q_lin"):
            head_dim = attn.q_lin.weight.shape[0] // num_heads
            keep_idx = torch.tensor(
                [h * head_dim + d for h in keep_heads for d in range(head_dim)],
                dtype=torch.long,
            )
            _slice_linear_rows(attn.q_lin, keep_idx)
            _slice_linear_rows(attn.k_lin, keep_idx)
            _slice_linear_rows(attn.v_lin, keep_idx)
            _slice_linear_cols(attn.out_lin, keep_idx)
            attn.n_heads = len(keep_heads)
            attn.dim_per_head = head_dim
            return
        raise RuntimeError(
            "attention_head_pruning: unrecognized attention layout "
            f"({type(attn).__name__}); refusing to fake a prune"
        )

    def export(self, result: Any, output_dir: str) -> list[str]:
        """Export the sliced model as ONNX.

        A sliced BERT cannot round-trip through HF ``from_pretrained``:
        head_dim is derived as hidden_size / num_attention_heads, so a
        config claiming fewer heads recreates full-size projections.
        The ONNX graph, by contrast, contains the actual sliced shapes
        and loads under onnxruntime with a genuinely smaller file.
        """
        import os

        os.makedirs(output_dir, exist_ok=True)
        dummy = getattr(result, "_autoopt_dummy_inputs", None)
        if dummy is None:
            raise RuntimeError(
                "attention_head_pruning: no dummy inputs stashed by execute(); "
                "cannot export sliced model"
            )
        result.eval()
        onnx_path = os.path.join(output_dir, "model_pruned.onnx")
        torch.onnx.export(
            result,
            dummy,
            onnx_path,
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch_size"},
                "attention_mask": {0: "batch_size"},
                "logits": {0: "batch_size"},
            },
            opset_version=18,
        )
        return [onnx_path]
