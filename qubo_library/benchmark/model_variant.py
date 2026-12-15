from dataclasses import dataclass
from hashlib import sha256

from qubo_library.enums.modelnames import (
    CQMModelName,
    MIPModelName,
    ModelName,
    QUBOModelName,
)


def model_name_from_value(value: str | ModelName) -> ModelName:
    if isinstance(value, ModelName):
        return value

    for model_name_type in (MIPModelName, QUBOModelName, CQMModelName):
        try:
            return model_name_type(value)
        except (TypeError, ValueError):
            continue

    raise ValueError(f"Unknown model name: {value!r}")


@dataclass(frozen=True)
class ModelVariant:
    """A display identity for one concrete formulation/configuration."""

    title: str
    model_name: ModelName

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise ValueError("Model variant title must be a non-empty string.")
        if not isinstance(self.model_name, ModelName):
            raise TypeError("model_name must be a ModelName enum member.")

    @classmethod
    def from_value(cls, value: "ModelVariant | ModelName | dict") -> "ModelVariant":
        if isinstance(value, cls):
            return value
        if isinstance(value, ModelName):
            return cls(title=value.value, model_name=value)
        if isinstance(value, dict):
            try:
                return cls(
                    title=value["title"],
                    model_name=model_name_from_value(value["model_name"]),
                )
            except KeyError as exc:
                raise ValueError(
                    "Model variant dictionaries need 'title' and 'model_name'."
                ) from exc
        raise TypeError(
            "Model variants must be ModelVariant, ModelName, or a variant dictionary."
        )

    def to_dict(self) -> dict[str, str]:
        return {"title": self.title, "model_name": self.model_name.value}

    @property
    def filename_suffix(self) -> str:
        if self.title == self.model_name.value:
            return ""
        token = sha256(f"{self.model_name.value}\0{self.title}".encode()).hexdigest()[
            :16
        ]
        return f"_variant_{token}"


def model_variants_from_library(library: dict) -> list[ModelVariant]:
    raw_variants = library.get("model_variants")
    if raw_variants is None:
        model_names = library.get("model_names")
        if not model_names:
            instance_ids = library.get("instance_ids", {})
            if instance_ids:
                first_instance = next(iter(instance_ids.values()))
                model_names = list(first_instance.get("model_filenames", {}))
            else:
                model_names = []
        variants = [
            ModelVariant.from_value(model_name_from_value(model_name))
            for model_name in model_names
        ]
    else:
        variants = [ModelVariant.from_value(variant) for variant in raw_variants]

    titles = [variant.title for variant in variants]
    if len(titles) != len(set(titles)):
        raise ValueError("Model variant titles must be unique within a library.")
    if not variants:
        raise ValueError("A benchmark library must define at least one model variant.")

    declared_model_names = library.get("model_names")
    if declared_model_names:
        declared = {model_name_from_value(name).value for name in declared_model_names}
        actual = {variant.model_name.value for variant in variants}
        if declared != actual:
            raise ValueError(
                "model_names must match the model types declared in model_variants."
            )

    return variants
