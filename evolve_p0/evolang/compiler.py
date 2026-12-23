"""Shape checker and small execution-plan compiler for EvoLang 0.1."""

from dataclasses import dataclass

from .parser import Experiment


@dataclass(frozen=True)
class LayerPlan:
    operation: str
    input_shape: tuple[str, ...]
    output_shape: tuple[str, ...]
    dtype: str


@dataclass(frozen=True)
class ExecutionPlan:
    experiment: Experiment
    layers: tuple[LayerPlan, ...]

    def model_kwargs(self, model_name: str) -> dict[str, int | float]:
        spec = self.experiment.model
        kwargs: dict[str, int | float] = {"hidden": spec.hidden, "emb": spec.embedding}
        if model_name != "GRU":
            kwargs["context"] = spec.context
        if model_name in {"Sparse-fest", "Sparse-dynamisch"}:
            kwargs["density"] = spec.density
        return kwargs

    def describe_shapes(self) -> str:
        return " -> ".join(
            f"{layer.operation} {format_shape(layer.output_shape)}:{layer.dtype}"
            for layer in self.layers
        )


def format_shape(shape: tuple[str, ...]) -> str:
    return "[" + ", ".join(shape) + "]"


def compile_experiment(experiment: Experiment) -> ExecutionPlan:
    """Validate the byte-MLP dimensions and lower them to a shape plan."""
    spec = experiment.model
    if spec.input != "bytes" or spec.output != "bytes":
        raise ValueError("EvoLang 0.1 Modell muss bytes einlesen und bytes ausgeben")
    if spec.activation != "gelu":
        raise ValueError("EvoLang 0.1 unterstützt für dense derzeit nur gelu")

    token_shape = ("B", "T")
    embedded_shape = ("B", "T", str(spec.embedding))
    context_width = spec.context * spec.embedding
    context_shape = ("B", "T", str(context_width))
    hidden_shape = ("B", "T", str(spec.hidden))
    output_shape = ("B", "T", "256")
    layers = (
        LayerPlan("input_bytes", (), token_shape, "uint8"),
        LayerPlan("byte_indices", token_shape, token_shape, "int64"),
        LayerPlan("embedding", token_shape, embedded_shape, "float32"),
        LayerPlan(f"context_window({spec.context})", embedded_shape, context_shape, "float32"),
        LayerPlan("dense", context_shape, hidden_shape, "float32"),
        LayerPlan("gelu", hidden_shape, hidden_shape, "float32"),
        LayerPlan("output_bytes", hidden_shape, output_shape, "logits[256]"),
    )
    return ExecutionPlan(experiment=experiment, layers=layers)
