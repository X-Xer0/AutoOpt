from dataclasses import dataclass, field
from typing import Literal


@dataclass
class TransformationStep:
    plugin_id: str
    params: dict = field(default_factory=dict)


@dataclass
class PipelineSpec:
    steps: list[TransformationStep] = field(default_factory=list)
    source: Literal["preset", "search"] = "preset"
