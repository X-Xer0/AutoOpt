import random
from typing import Any

import torch
from torch import nn, optim

from .base import OptimizerPlugin, PluginConfig, save_model_safetensors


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
    kl_loss = nn.KLDivLoss(reduction="batchmean")(soft_student, soft_teacher) * (
        temperature**2
    )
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
        config: PluginConfig = prepared_state["config"]

        texts = config.train_texts
        labels_list = config.train_labels
        if not texts or not labels_list or len(texts) != len(labels_list):
            raise RuntimeError(
                "distillation requires real training data: pass "
                "PluginConfig(train_texts=..., train_labels=...) (the "
                "orchestrator loads them from the job's dataset). "
                "Refusing to train on placeholder data."
            )

        if config.student_hf_id:
            from transformers import AutoModelForSequenceClassification

            student = AutoModelForSequenceClassification.from_pretrained(
                config.student_hf_id,
                trust_remote_code=False,
                use_safetensors=True,
            )
        else:
            from autoopt_ml.loading.model_factory import create_tiny_bert

            student, _ = create_tiny_bert(num_labels=teacher.config.num_labels)

        if student.config.vocab_size != teacher.config.vocab_size:
            raise RuntimeError(
                "distillation: student/teacher vocab mismatch "
                f"({student.config.vocab_size} vs {teacher.config.vocab_size})"
            )
        if student.config.num_labels != teacher.config.num_labels:
            raise RuntimeError(
                "distillation: student/teacher num_labels mismatch "
                f"({student.config.num_labels} vs {teacher.config.num_labels})"
            )
        student.config.id2label = getattr(teacher.config, "id2label", None)

        torch.manual_seed(config.random_seed)
        random.seed(config.random_seed)
        teacher.eval()
        student.train()
        optimizer = optim.AdamW(student.parameters(), lr=config.learning_rate)

        samples = list(zip(texts, labels_list, strict=True))
        if config.max_train_samples:
            samples = samples[: config.max_train_samples]

        for epoch in range(max(1, config.num_epochs)):
            random.shuffle(samples)
            for start in range(0, len(samples), config.batch_size):
                batch = samples[start : start + config.batch_size]
                batch_texts = [t for t, _ in batch]
                batch_labels = [y for _, y in batch]
                encoded = tokenizer(
                    batch_texts,
                    padding="max_length",
                    truncation=True,
                    max_length=config.max_sequence_length,
                    return_tensors="pt",
                )
                labels = torch.tensor(batch_labels, dtype=torch.long)
                optimizer.zero_grad()
                with torch.no_grad():
                    teacher_out = teacher(
                        encoded["input_ids"], attention_mask=encoded["attention_mask"]
                    )
                student_out = student(
                    encoded["input_ids"], attention_mask=encoded["attention_mask"]
                )
                loss = distillation_loss(
                    student_out.logits,
                    teacher_out.logits,
                    labels,
                    temperature=config.temperature,
                    alpha=config.alpha,
                )
                loss.backward()
                optimizer.step()

        student.eval()
        return student

    def export(self, result: Any, output_dir: str) -> list[str]:
        return save_model_safetensors(result, output_dir)
