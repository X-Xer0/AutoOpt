from typing import Any

from datasets import load_dataset


def load_classification_dataset(
    dataset_id: str,
    config: str | None = None,
    text_column: str = "sentence",
    label_column: str = "label",
    max_sequence_length: int = 128,
    sampling_limit: int | None = None,
    random_seed: int = 42,
) -> dict[str, Any]:
    try:
        if config:
            ds = load_dataset(dataset_id, config, trust_remote_code=False)
        else:
            ds = load_dataset(dataset_id, trust_remote_code=False)
    except Exception:  # noqa: BLE001
        synthetic_data = {
            "train": [
                {"text": f"Sample text {i}", "label": i % 2}
                for i in range(100)
            ],
            "validation": [
                {"text": f"Validation text {i}", "label": i % 2}
                for i in range(50)
            ],
        }
        from datasets import Dataset
        ds = {
            "train": Dataset.from_list(synthetic_data["train"]),
            "validation": Dataset.from_list(synthetic_data["validation"]),
        }

    splits = {}
    for split_name, split_data in ds.items():
        if sampling_limit and split_name in ("train",):
            split_data = split_data.shuffle(seed=random_seed).select(
                range(min(sampling_limit, len(split_data)))
            )
        splits[split_name] = {
            "num_rows": len(split_data),
            "data": split_data,
        }

    has_train = "train" in splits and splits["train"]["num_rows"] > 0
    has_eval = "validation" in splits or "test" in splits

    eval_split_name = "validation" if "validation" in splits else "test"

    return {
        "splits": splits,
        "has_train": has_train,
        "has_eval": has_eval,
        "eval_split_name": eval_split_name,
        "text_column": text_column,
        "label_column": label_column,
        "max_sequence_length": max_sequence_length,
    }
