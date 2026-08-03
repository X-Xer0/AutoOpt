import os
from typing import Any

import torch
from torch import nn, optim

from .base import OptimizerPlugin, PluginConfig


def distillation_loss(
    logits_student: torch.Tensor,
    logits_teacher: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 4.0,
    alpha: float = 0.5,
) -> torch.Tensor:
    ce_loss = nn.CrossEntropyLoss()(logits_student, labels)

    soft_student = nn.functional.log_softmax(logits_student / temperature, dim=-1)
    soft_teacher = nn.functional.softmax(logits_teacher / temperature, dim=-1)
    kl_loss = nn.KLDivLoss(reduction="batchmean")(soft_student, soft_teacher) * (temperature ** 2)

    return alpha * ce_loss + (1 - alpha) * kl_loss


class DistillationPlugin(OptimizerPlugin):
    plugin_id = "distillation"
    plugin_name = "Knowledge Distillation"
    description = "Distill knowledge from a teacher model into a smaller student"

    def prepare(self, model: Any, tokenizer: Any, config: PluginConfig) -> dict[str, Any]:
        return {
            "teacher_model": model,
            "tokenizer": tokenizer,
            "config": config,
            "train_dataset": None,
        }

    def execute(self, prepared_state: dict[str, Any]) -> Any:
        teacher = prepared_state["teacher_model"]
        tokenizer = prepared_state["tokenizer"]
        config = prepared_state["config"] if hasattr(prepared_state["config"], "temperature") else PluginConfig()

        try:
            from transformers import AutoModelForSequenceClassification
            student = AutoModelForSequenceClassification.from_pretrained(
                "distilbert-base-uncased",
                num_labels=teacher.config.num_labels if hasattr(teacher, "config") else 2,
                trust_remote_code=False,
                use_safetensors=True,
                ignore_mismatched_sizes=True,
            )
        except Exception:  # noqa: BLE001
            from autoopt_ml.loading.model_factory import create_tiny_bert
            student, _ = create_tiny_bert()
            student.config.id2label = getattr(teacher, "config", None) and getattr(teacher.config, "id2label", None)

        teacher.eval()
        student.train()

        optimizer = optim.AdamW(student.parameters(), lr=2e-5)
        temperature = getattr(config, "temperature", 4.0) if hasattr(config, "temperature") else 4.0
        alpha = getattr(config, "alpha", 0.5) if hasattr(config, "alpha") else 0.5

        dummy_texts = ["train sample one", "train sample two", "train sample three"]
        encoded = tokenizer(
            dummy_texts,
            padding="max_length",
            truncation=True,
            max_length=32,
            return_tensors="pt",
        )

        teacher.to("cpu")
        labels = torch.randint(0, 2, (encoded["input_ids"].size(0),))
        for epoch in range(1):
            optimizer.zero_grad()
            with torch.no_grad():
                teacher_out = teacher(encoded["input_ids"], attention_mask=encoded["attention_mask"])
            student_out = student(encoded["input_ids"], attention_mask=encoded["attention_mask"])
            loss = distillation_loss(
                student_out.logits,
                teacher_out.logits,
                labels,
                temperature=temperature,
                alpha=alpha,
            )
            loss.backward()
            optimizer.step()

        student.eval()
        return student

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
