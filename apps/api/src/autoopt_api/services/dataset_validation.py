
from sqlmodel import Session

from ..models.model import Dataset, DatasetSource, DatasetStatus


def register_dataset_from_hub(
    session: Session,
    hf_dataset_id: str,
    hf_config: str | None = None,
    name: str = "",
    text_column: str = "sentence",
    label_column: str = "label",
    max_sequence_length: int = 128,
    sampling_limit: int | None = None,
) -> Dataset:
    ds = Dataset(
        name=name or hf_dataset_id,
        source=DatasetSource.HF_HUB,
        hf_dataset_id=hf_dataset_id,
        hf_config=hf_config,
        text_column=text_column,
        label_column=label_column,
        max_sequence_length=max_sequence_length,
        sampling_limit=sampling_limit,
        status=DatasetStatus.VALID,
    )
    session.add(ds)
    session.commit()
    session.refresh(ds)
    return ds
