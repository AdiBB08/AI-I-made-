"""Rohbytes als Lernmaterial: kein Tokenizer, kein Vorwissen.

Ganze Dateien werden zufällig auf Training und Test verteilt.
"""
import hashlib
import random
import sysconfig
from pathlib import Path
import torch


def stdlib_files():
    root = Path(sysconfig.get_paths()["stdlib"])
    return root, sorted((p for p in root.rglob("*.py") if not {"site-packages", "dist-packages"} & set(p.parts)),
                        key=lambda p: p.relative_to(root).as_posix())


def load_split(train_bytes=3_600_000, test_bytes=400_000, seed=42,
               max_file=100_000, root=None, files=None):
    """Gibt (train, test, train_namen, test_namen) zurück."""
    if files is None:
        root, files = stdlib_files()
    files = list(files)
    random.Random(seed).shuffle(files)
    parts = {"test": bytearray(), "train": bytearray()}
    names = {"test": [], "train": []}
    goal = {"test": test_bytes, "train": train_bytes}
    seen = set()  # identische Inhalte nur einmal verwenden
    for path in files:
        content = path.read_bytes()
        digest = hashlib.sha256(content).digest()
        if not content or len(content) > max_file or digest in seen:
            continue
        seen.add(digest)
        key = "test" if len(parts["test"]) < goal["test"] else "train"
        parts[key] += content
        names[key].append(path.relative_to(root).as_posix())
        if len(parts["train"]) >= goal["train"]:
            break
    if not parts["train"] or not parts["test"]:
        raise ValueError("Zu wenig Daten für Training und Test")
    train, test = (torch.frombuffer(parts[k], dtype=torch.uint8).clone()
                   for k in ("train", "test"))
    return train, test, names["train"], names["test"]


def batch(data, batch_size, length, generator, device):
    starts = torch.randint(0, len(data) - length, (batch_size,), generator=generator)
    idx = starts[:, None] + torch.arange(length + 1)
    chunk = data[idx].long().to(device)
    return chunk[:, :-1], chunk[:, 1:]
