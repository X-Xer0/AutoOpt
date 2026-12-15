
from sqlmodel import Session, select

from ..models.model import Model, ModelSource, ModelStatus


def register_model_from_hub(
    session: Session,
    hf_model_id: str,
    revision: str = "main",
    owner_id: str | None = None,
) -> Model:
    existing = session.exec(
        select(Model).where(
            Model.hf_model_id == hf_model_id,
            Model.revision == revision,
        )
    ).first()
    if existing:
        return existing

    from autoopt_ml.loading.model_loader import load_model_metadata

    metadata = load_model_metadata(hf_model_id, revision=revision, load_weights=False)

    model = Model(
        hf_model_id=metadata.hf_model_id,
        revision=metadata.revision,
        task_type="sequence_classification",
        architecture=metadata.architecture,
        label_map=metadata.label_map,
        num_parameters=metadata.num_parameters,
        license=metadata.license,
        source=ModelSource.HF_HUB,
        status=ModelStatus.VALID,
        owner_id=owner_id,
    )
    session.add(model)
    session.commit()
    session.refresh(model)
    return model


def get_model(session: Session, model_id: str) -> Model | None:
    return session.get(Model, model_id)


def list_models(
    session: Session,
    status: str | None = None,
    limit: int = 50,
    offset: int = 0,
) -> list[Model]:
    statement = select(Model)
    if status:
        statement = statement.where(Model.status == status)
    statement = statement.offset(offset).limit(limit)
    return list(session.exec(statement).all())
