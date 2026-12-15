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
    """Load an HF classification dataset.

    Raises RuntimeError (chaining the original error) when the dataset
    cannot be loaded or lacks the requested columns. Never substitutes
    synthetic data: silently evaluating on fabricated rows would corrupt
    every downstream quality number.
    """
    try:
        if config:
            ds = load_dataset(dataset_id, config, trust_remote_code=False)
        else:
            ds = load_dataset(dataset_id, trust_remote_code=False)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load dataset {dataset_id!r} (config={config!r}): {exc}"
        ) from exc

    if not hasattr(ds, "items"):
        raise RuntimeError(
            f"Dataset {dataset_id!r} did not return named splits; "
            "a train/eval split mapping is required"
        )

    splits: dict[str, Any] = {}
    for split_name, split_data in ds.items():
        # Validate columns on a sample row when the split is non-empty.
        if len(split_data) > 0:
            sample = split_data[0]
            missing = [c for c in (text_column, label_column) if c not in sample]
            if missing:
                raise RuntimeError(
                    f"Dataset {dataset_id!r} split {split_name!r} is missing "
                    f"columns {missing} (available: {sorted(sample.keys())}); "
                    f"pass text_column/label_column matching the dataset"
                )
        if sampling_limit:
            split_data = split_data.shuffle(seed=random_seed).select(
                range(min(sampling_limit, len(split_data)))
            )
        splits[split_name] = {"num_rows": len(split_data), "data": split_data}

    has_train = "train" in splits and splits["train"]["num_rows"] > 0
    if "validation" in splits and splits["validation"]["num_rows"] > 0:
        eval_split_name = "validation"
    elif "test" in splits and splits["test"]["num_rows"] > 0:
        eval_split_name = "test"
    else:
        eval_split_name = None

    return {
        "splits": splits,
        "has_train": has_train,
        "has_eval": eval_split_name is not None,
        "eval_split_name": eval_split_name,
        "text_column": text_column,
        "label_column": label_column,
        "max_sequence_length": max_sequence_length,
        "is_synthetic": False,
    }
