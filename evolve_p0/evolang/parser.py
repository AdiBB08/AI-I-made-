"""Small, strict parser for EvoLang 0.1 experiment declarations."""

from dataclasses import dataclass, field
from pathlib import Path
import re


MODEL_NAMES = {"MLP", "GRU", "Sparse-fest", "Sparse-dynamisch"}


@dataclass(frozen=True)
class ModelSpec:
    input: str = "bytes"
    context: int = 8
    embedding: int = 32
    hidden: int = 256
    activation: str = "gelu"
    output: str = "bytes"
    density: float = 0.5


@dataclass(frozen=True)
class Experiment:
    name: str
    device: str = "auto"
    seed: int = 1
    runs: int = 3
    steps: int = 1000
    sequence: int = 128
    batch: int = 64
    models: tuple[str, ...] = ("MLP", "GRU", "Sparse-fest", "Sparse-dynamisch")
    data: str = "stdlib_python"
    objective: str = "next_byte_cross_entropy"
    optimizer: str = "adamw"
    learning_rate: float = 0.003
    metric: str = "bits_per_byte"
    model: ModelSpec = field(default_factory=ModelSpec)
    ram_gib: float = 8.0
    vram_gib: float = 4.0
    rewire_every: int = 100
    rewire_fraction: float = 0.1


HEADER = re.compile(r"experiment\s+([A-Za-z_][A-Za-z_0-9]*)\s*\{")
MEMORY = re.compile(
    r"memory\s+ram\s*<=\s*(\d+(?:\.\d+)?)\s*GiB\s*,\s*"
    r"vram\s*<=\s*(\d+(?:\.\d+)?)\s*GiB"
)
REWIRE = re.compile(
    r"rewire\s+every\s+(\d+)\s+steps\s*,\s*fraction\s+(\d+(?:\.\d+)?)"
)


def parse_text(source: str) -> Experiment:
    lines = [(n, line.split("#", 1)[0].strip())
             for n, line in enumerate(source.splitlines(), 1)]
    lines = [(n, line) for n, line in lines if line]
    if not lines:
        raise ValueError("EvoLang-Datei ist leer")
    match = HEADER.fullmatch(lines[0][1])
    if not match:
        raise ValueError(f"Zeile {lines[0][0]}: erwartet 'experiment NAME {{'")
    name = match.group(1)
    if lines[-1][1] != "}":
        raise ValueError(f"Zeile {lines[-1][0]}: erwartet schließende Klammer '}}'")

    values = {}
    model_values = {}
    in_model = False
    model_seen = False
    for line_number, line in lines[1:-1]:
        if line == "model {" and not in_model:
            if model_seen:
                raise ValueError(f"Zeile {line_number}: model-Block wurde mehrfach gesetzt")
            in_model = True
            model_seen = True
            continue
        if line == "}" and in_model:
            in_model = False
            continue
        if line == "}" or line == "model {":
            raise ValueError(f"Zeile {line_number}: unerwarteter Blockabschluss oder Blockstart")
        if in_model:
            model_match = re.fullmatch(r"(context|embedding|hidden)\s+(\d+)", line)
            if model_match:
                key, value = model_match.group(1), int(model_match.group(2))
            elif m := re.fullmatch(r"density\s+(\d+(?:\.\d+)?)", line):
                key, value = "density", float(m.group(1))
            elif line in {"input bytes", "output bytes"}:
                key, value = line.split()
            elif line == "activation gelu":
                key, value = "activation", "gelu"
            else:
                raise ValueError(f"Zeile {line_number}: unbekannte Modellanweisung: {line}")
            if key in model_values:
                raise ValueError(f"Zeile {line_number}: Modellwert '{key}' wurde mehrfach gesetzt")
            model_values[key] = value
            continue
        parsed = None
        if line in {"device auto", "device cpu", "device cuda"}:
            parsed = ("device", line.split()[1])
        elif m := re.fullmatch(r"seed\s+(\d+)", line):
            parsed = ("seed", int(m.group(1)))
        elif m := re.fullmatch(r"runs\s+(\d+)", line):
            parsed = ("runs", int(m.group(1)))
        elif m := re.fullmatch(r"steps\s+(\d+)", line):
            parsed = ("steps", int(m.group(1)))
        elif m := re.fullmatch(r"sequence\s+(\d+)", line):
            parsed = ("sequence", int(m.group(1)))
        elif m := re.fullmatch(r"batch\s+(\d+)", line):
            parsed = ("batch", int(m.group(1)))
        elif m := re.fullmatch(r"data\s+([A-Za-z_][A-Za-z_0-9]*)", line):
            parsed = ("data", m.group(1))
        elif m := re.fullmatch(r"objective\s+([A-Za-z_][A-Za-z_0-9]*)", line):
            parsed = ("objective", m.group(1))
        elif m := re.fullmatch(r"optimizer\s+([A-Za-z_][A-Za-z_0-9]*)", line):
            parsed = ("optimizer", m.group(1))
        elif m := re.fullmatch(r"learning_rate\s+(\d+(?:\.\d+)?)", line):
            parsed = ("learning_rate", float(m.group(1)))
        elif m := re.fullmatch(r"metric\s+([A-Za-z_][A-Za-z_0-9]*)", line):
            parsed = ("metric", m.group(1))
        elif m := re.fullmatch(r"models\s+([A-Za-z, -]+)", line):
            parsed = ("models", tuple(part.strip() for part in m.group(1).split(",")))
        elif m := MEMORY.fullmatch(line):
            values["ram_gib"], values["vram_gib"] = map(float, m.groups())
            continue
        elif m := REWIRE.fullmatch(line):
            values["rewire_every"] = int(m.group(1))
            values["rewire_fraction"] = float(m.group(2))
            continue
        if parsed is None:
            raise ValueError(f"Zeile {line_number}: unbekannte EvoLang-Anweisung: {line}")
        key, value = parsed
        if key in values:
            raise ValueError(f"Zeile {line_number}: '{key}' wurde mehrfach gesetzt")
        values[key] = value

    if in_model:
        raise ValueError("model-Block wurde nicht geschlossen")

    unknown = set(values.get("models", ())) - MODEL_NAMES
    if unknown:
        raise ValueError(f"Unbekannte Modelle: {', '.join(sorted(unknown))}")
    if "models" in values and not values["models"]:
        raise ValueError("'models' muss mindestens ein Modell enthalten")
    if values.get("data", "stdlib_python") != "stdlib_python":
        raise ValueError("EvoLang 0.1 unterstützt derzeit nur data stdlib_python")
    if values.get("objective", "next_byte_cross_entropy") != "next_byte_cross_entropy":
        raise ValueError("Nicht unterstützte Lernaufgabe; erwartet next_byte_cross_entropy")
    if values.get("optimizer", "adamw") != "adamw":
        raise ValueError("EvoLang 0.1 unterstützt derzeit nur optimizer adamw")
    if values.get("metric", "bits_per_byte") != "bits_per_byte":
        raise ValueError("EvoLang 0.1 unterstützt derzeit nur metric bits_per_byte")
    for key in ("seed", "runs", "steps", "sequence", "batch", "rewire_every"):
        if key in values and values[key] < 1:
            raise ValueError(f"'{key}' muss mindestens 1 sein")
    if values.get("ram_gib", 8.0) <= 0 or values.get("vram_gib", 4.0) <= 0:
        raise ValueError("RAM- und VRAM-Budgets müssen größer als 0 sein")
    fraction = values.get("rewire_fraction", 0.1)
    if not 0 < fraction <= 1:
        raise ValueError("rewire fraction muss größer als 0 und höchstens 1 sein")
    if values.get("learning_rate", 0.003) <= 0:
        raise ValueError("learning_rate muss größer als 0 sein")
    for key in ("context", "embedding", "hidden"):
        if model_values.get(key, 1) < 1:
            raise ValueError(f"Modellwert '{key}' muss mindestens 1 sein")
    density = model_values.get("density", 0.5)
    if not 0 < density <= 1:
        raise ValueError("model density muss größer als 0 und höchstens 1 sein")
    model = ModelSpec(**model_values)
    return Experiment(name=name, model=model, **values)


def parse_file(path: str | Path) -> Experiment:
    path = Path(path)
    try:
        source = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Kann EvoLang-Datei nicht lesen: {path}: {exc}") from exc
    return parse_text(source)
