ALLOWED_MODEL_TYPES = {
    "bert",
    "roberta",
    "distilbert",
    "albert",
    "electra",
    "xlm-roberta",
    "deberta",
    "deberta-v2",
}


def is_architecture_allowed(model_type: str) -> bool:
    return model_type in ALLOWED_MODEL_TYPES
