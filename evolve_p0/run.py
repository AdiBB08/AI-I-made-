import argparse, csv, json, math, statistics, subprocess, sys, time
from pathlib import Path
import torch
from torch.nn import functional as F
from core.data import load_split, batch
from core.memory import MemoryBudget, GB
from core.models import MLP, GRU, FixedSparseMLP, DynamicSparseMLP, bigram_bits
from evolang import compile_experiment, parse_file

MODELS = {"MLP": MLP, "GRU": GRU,
          "Sparse-fest": FixedSparseMLP,
          "Sparse-dynamisch": DynamicSparseMLP}


@torch.no_grad()
def evaluate(model, data, device, length, batch_size):
    model.eval()
    g = torch.Generator().manual_seed(123)  # für alle Modelle gleiche Stichprobe
    losses = []
    for _ in range(50):
        x, y = batch(data, batch_size, length, g, device)
        losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
    model.train()
    return sum(losses) / len(losses) / math.log(2)


def train(name, seed, args):
    """Ein Modell, ein Seed. Läuft in einem eigenen Prozess."""
    train_data, test_data, _, _ = load_split()
    torch.manual_seed(seed)
    budget = MemoryBudget(args.ram_gb, args.vram_gb, args.device)
    model_kwargs = {"hidden": args.hidden, "emb": args.embedding}
    if name != "GRU":
        model_kwargs["context"] = args.context
    if name in {"Sparse-fest", "Sparse-dynamisch"}:
        model_kwargs["density"] = args.density
    model = MODELS[name](**model_kwargs).to(args.device)
    if args.optimizer != "adamw":
        raise ValueError(f"Nicht unterstützter Optimierer: {args.optimizer}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    g = torch.Generator().manual_seed(seed)

    def step_once():
        x, y = batch(train_data, args.batch_size, args.length, g, args.device)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
        return loss

    def sync():
        if args.device.startswith("cuda"):
            torch.cuda.synchronize()

    warmup = min(10, args.steps - 1)  # Startaufwand nicht mitmessen
    for _ in range(warmup):
        step_once()
    sync()
    start = time.perf_counter()
    for step in range(warmup, args.steps):
        loss = step_once()
        if name == "Sparse-dynamisch" and step > 0 and step % args.rewire_every == 0:
            model.rewire(opt, args.rewire_fraction)
        if step % 50 == 0:
            budget.check()
        if step % 250 == 0:
            print(f"{name} Seed {seed} Schritt {step}: {loss.item() / math.log(2):.3f}",
                  file=sys.stderr, flush=True)
    sync()
    seconds = time.perf_counter() - start
    test_bits = evaluate(model, test_data, args.device, args.length, args.batch_size)
    train_bits = evaluate(model, train_data, args.device, args.length, args.batch_size)
    budget.check()
    parameter_count = (model.effective_parameters() if hasattr(model, "effective_parameters")
                       else sum(p.numel() for p in model.parameters()))
    return {"modell": name, "seed": seed,
            "parameter": parameter_count,
            "test_bit": test_bits, "train_bit": train_bits, "sekunden": seconds,
            "ram_gb": budget.peak_ram / GB, "vram_gb": budget.peak_vram() / GB}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--length", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--learning-rate", type=float, default=3e-3)
    p.add_argument("--optimizer", default="adamw")
    p.add_argument("--context", type=int, default=8)
    p.add_argument("--embedding", type=int, default=32)
    p.add_argument("--hidden", type=int, default=256)
    p.add_argument("--density", type=float, default=0.5)
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--ram-gb", type=float, default=8)
    p.add_argument("--vram-gb", type=float, default=4)
    p.add_argument("--rewire-every", type=int, default=100,
                   help="Schritte zwischen Umverdrahtungen des dynamischen Netzes")
    p.add_argument("--rewire-fraction", type=float, default=0.1,
                   help="Anteil der Verbindungen je Umverdrahtung")
    p.add_argument("--models", default=",".join(MODELS),
                   help="Kommagetrennte Modelle; z.B. Sparse-fest,Sparse-dynamisch")
    p.add_argument("--config", help="EvoLang-Experimentdatei (.evo)")
    p.add_argument("--check-config", action="store_true",
                   help="EvoLang-Datei nur einlesen und prüfen, ohne Training")
    p.add_argument("--seed", type=int, default=1, help="Erster Trainings-Seed")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--worker", nargs=2, metavar=("MODELL", "SEED"), help=argparse.SUPPRESS)
    args = p.parse_args()
    if args.worker:
        print(json.dumps(train(args.worker[0], int(args.worker[1]), args)))
        return

    experiment = None
    execution_plan = None
    if args.config:
        try:
            experiment = parse_file(args.config)
            execution_plan = compile_experiment(experiment)
        except ValueError as exc:
            p.error(str(exc))
        args.steps = experiment.steps
        args.length = experiment.sequence
        args.batch_size = experiment.batch
        args.learning_rate = experiment.learning_rate
        args.optimizer = experiment.optimizer
        args.context = experiment.model.context
        args.embedding = experiment.model.embedding
        args.hidden = experiment.model.hidden
        args.density = experiment.model.density
        args.seeds = experiment.runs
        args.seed = experiment.seed
        args.ram_gb = experiment.ram_gib
        args.vram_gb = experiment.vram_gib
        args.rewire_every = experiment.rewire_every
        args.rewire_fraction = experiment.rewire_fraction
        args.models = ",".join(experiment.models)
        args.device = ("cuda" if torch.cuda.is_available() else "cpu") if experiment.device == "auto" else experiment.device

    selected_models = [name.strip() for name in args.models.split(",") if name.strip()]
    unknown_models = sorted(set(selected_models) - set(MODELS))
    if unknown_models or not selected_models:
        p.error(f"Unbekannte oder fehlende Modelle: {', '.join(unknown_models) or args.models}")
    if args.check_config:
        if experiment is None:
            p.error("--check-config benötigt eine --config-Datei")
        print(f"EvoLang gültig: {experiment.name}; Modelle: {', '.join(selected_models)}; "
              f"Daten {experiment.data}, Aufgabe {experiment.objective}, "
              f"Optimierer {experiment.optimizer} bei {experiment.learning_rate:g}; "
              f"Modellformen {execution_plan.describe_shapes()}; "
              f"{args.seeds} Seeds, {args.steps} Schritte, Gerät {args.device}")
        return

    train_data, test_data, train_files, test_files = load_split()
    Path("testdateien.txt").write_text("\n".join(test_files), encoding="utf-8")
    print(f"Gerät: {args.device}")
    print(f"Training: {len(train_files)} Dateien, {len(train_data)} Bytes")
    print(f"Test: {len(test_files)} andere Dateien, {len(test_data)} Bytes (testdateien.txt)")
    print(f"Bigramm Test: {bigram_bits(train_data, test_data):.3f} Bit/Byte", flush=True)

    rows = []
    for name in selected_models:
        for seed in range(args.seed, args.seed + args.seeds):
            model_kwargs = execution_plan.model_kwargs(name) if execution_plan else {
                "context": args.context, "emb": args.embedding, "hidden": args.hidden,
                "density": args.density,
            }
            cmd = [sys.executable, "-u", __file__, "--worker", name, str(seed),
                   "--steps", str(args.steps), "--length", str(args.length),
                   "--batch-size", str(args.batch_size),
                   "--learning-rate", str(args.learning_rate),
                   "--optimizer", args.optimizer,
                   "--context", str(args.context),
                   "--embedding", str(args.embedding),
                   "--hidden", str(args.hidden),
                   "--density", str(args.density),
                   "--ram-gb", str(args.ram_gb), "--vram-gb", str(args.vram_gb),
                   "--rewire-every", str(args.rewire_every),
                   "--rewire-fraction", str(args.rewire_fraction),
                   "--device", args.device]
            for key, value in model_kwargs.items():
                flag = {"context": "--context", "emb": "--embedding",
                        "hidden": "--hidden", "density": "--density"}[key]
                cmd.extend([flag, str(value)])
            out = subprocess.run(cmd, stdout=subprocess.PIPE, text=True, check=True).stdout
            rows.append(json.loads(out.strip().splitlines()[-1]))

    result_path = "ergebnisse_p1.csv" if "Sparse-dynamisch" in selected_models else "ergebnisse.csv"
    with open(result_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"Einzelergebnisse: {result_path}")

    print(f"\nMittelwert aus {args.seeds} Läufen (+/- Streuung)")
    for name in selected_models:
        r = [x for x in rows if x["modell"] == name]
        def stat(key):
            v = [x[key] for x in r]
            spread = statistics.stdev(v) if len(v) > 1 else 0.0
            return statistics.mean(v), spread
        test, test_sd = stat("test_bit")
        print(f"{name}: Test {test:.3f} +/- {test_sd:.3f} | Training {stat('train_bit')[0]:.3f} | "
              f"{stat('sekunden')[0]:.1f} s | RAM {stat('ram_gb')[0]:.2f} GB | "
              f"VRAM {stat('vram_gb')[0]:.3f} GB | {r[0]['parameter']} Parameter")

    # Paired comparison: both variants use the same initialization seed.
    if {"Sparse-fest", "Sparse-dynamisch"}.issubset(selected_models):
        fixed = {x["seed"]: x["test_bit"] for x in rows if x["modell"] == "Sparse-fest"}
        dynamic = {x["seed"]: x["test_bit"] for x in rows if x["modell"] == "Sparse-dynamisch"}
        paired = [fixed[s] - dynamic[s] for s in sorted(fixed.keys() & dynamic.keys())]
        if paired:
            mean = statistics.mean(paired)
            spread = statistics.stdev(paired) if len(paired) > 1 else 0.0
            print(f"Gepaarter Testvorteil dynamisch (fest minus dynamisch): "
                  f"{mean:.3f} +/- {spread:.3f} Bit/Byte aus {len(paired)} Seeds")


if __name__ == "__main__":
    main()
