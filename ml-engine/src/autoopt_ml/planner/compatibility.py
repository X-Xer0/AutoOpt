from .candidate import PipelineSpec, TransformationStep


def generate_preset_candidates(
    has_gpu: bool = False,
    has_train_split: bool = True,
    max_candidates: int = 20,
) -> list[PipelineSpec]:
    candidates: list[PipelineSpec] = []

    candidates.append(PipelineSpec(steps=[], source="preset"))

    candidates.append(PipelineSpec(
        steps=[TransformationStep(plugin_id="dynamic_int8")],
        source="preset",
    ))

    candidates.append(PipelineSpec(
        steps=[TransformationStep(plugin_id="onnx_int8")],
        source="preset",
    ))

    if has_train_split:
        candidates.append(PipelineSpec(
            steps=[TransformationStep(plugin_id="distillation", params={"student_hf_id": "distilbert-base-uncased"})],
            source="preset",
        ))

    candidates.append(PipelineSpec(
        steps=[TransformationStep(plugin_id="attention_head_pruning", params={"pruning_ratio": 0.3})],
        source="preset",
    ))

    if has_train_split:
        candidates.append(PipelineSpec(
            steps=[
                TransformationStep(plugin_id="distillation", params={"student_hf_id": "distilbert-base-uncased"}),
                TransformationStep(plugin_id="onnx_int8"),
            ],
            source="preset",
        ))

    candidates.append(PipelineSpec(
        steps=[
            TransformationStep(plugin_id="attention_head_pruning", params={"pruning_ratio": 0.3}),
            TransformationStep(plugin_id="onnx_int8"),
        ],
        source="preset",
    ))

    return candidates[:max_candidates]
