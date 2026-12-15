"""Classification evaluation metrics (accuracy)."""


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
