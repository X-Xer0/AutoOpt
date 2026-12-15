"""Classification evaluation metrics (accuracy, macro/micro F1)."""


def _validate(predictions: list[int], references: list[int]) -> None:
    if len(predictions) != len(references):
        raise ValueError(
            f"predictions/references length mismatch: {len(predictions)} vs {len(references)}"
        )
    if not references:
        raise ValueError("cannot score empty references")


def compute_accuracy(predictions: list[int], references: list[int]) -> float:
    _validate(predictions, references)
    correct = sum(p == r for p, r in zip(predictions, references, strict=True))
    return correct / len(references)


def compute_f1(
    predictions: list[int],
    references: list[int],
    average: str = "macro",
) -> float:
    _validate(predictions, references)
    if average not in {"macro", "micro"}:
        raise ValueError(f"Unsupported average {average!r}; expected 'macro' or 'micro'")

    if average == "micro":
        return compute_accuracy(predictions, references)

    labels = sorted(set(references) | set(predictions))
    if len(labels) < 2:
        return compute_accuracy(predictions, references)

    f1_scores = []
    for label in labels:
        tp = sum(1 for p, r in zip(predictions, references, strict=True) if p == label and r == label)
        fp = sum(1 for p, r in zip(predictions, references, strict=True) if p == label and r != label)
        fn = sum(1 for p, r in zip(predictions, references, strict=True) if p != label and r == label)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_scores.append(
            2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        )
    return sum(f1_scores) / len(f1_scores)


def evaluate_model(model, tokenizer, texts: list[str], labels: list[int], batch_size: int = 32) -> float:
    """Run a sequence-classification model and return accuracy.

    Raises on empty/mismatched inputs rather than returning a
    success-shaped 0.0.
    """
    import torch

    if not texts or len(texts) != len(labels):
        raise ValueError("evaluate_model requires non-empty texts with matching labels")
    model.eval()
    predictions: list[int] = []
    with torch.no_grad():
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding="max_length",
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            kwargs = {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}
            if "token_type_ids" in encoded:
                kwargs["token_type_ids"] = encoded["token_type_ids"]
            logits = model(**kwargs).logits
            predictions.extend(int(i) for i in torch.argmax(logits, dim=-1).tolist())
    return compute_accuracy(predictions, list(labels))
