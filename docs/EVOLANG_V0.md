# EvoLang 0.1 – Entwurf

> Historischer Entwurf des Python/PyTorch-Prototyps. Der aktuelle native
> Compiler und die maßgebliche `.evo`-Syntax liegen unter `evolang_native/`.

Status: erste Spezifikation zur Diskussion und Umsetzung als Interpreter-Prototyp.

## Zweck

EvoLang soll Lernexperimente knapp und reproduzierbar beschreiben. Version 0.1
ist eine kleine Host-Sprache für Tensoren, Modelle, Trainingsschritte und
Ressourcenlimits. Sie ist noch keine allgemeine Programmiersprache und führt
keine selbständernden Programme aus.

## Entwurfsregeln

- Lesbare, statisch prüfbare Deklarationen statt impliziter Magie.
- Python/PyTorch ist zunächst die Referenz-Runtime; EvoLang-Programme müssen
  auf CPU ausführbar sein.
- Backend-spezifische Beschleunigung ist austauschbar und darf die Bedeutung
  eines Programms nicht ändern.
- Jeder Lauf benennt Datensatz, Zufalls-Seed, Speicherbudgets und Messwerte.
- Ein Experiment kann nur Daten und Dateien ändern, die ihm ausdrücklich
  übergeben wurden.

## Ausführbarer erster Teilumfang

Der erste Interpreter liest Experimentparameter und übergibt sie an die
PyTorch-Runtime. Modellschichten und Trainingsziele werden vorerst noch in
Python umgesetzt.

```evo
experiment sparse_topology_check {
    device auto
    seed 1
    runs 5
    steps 1000
    sequence 128
    batch 64
    models Sparse-fest, Sparse-dynamisch
    data stdlib_python
    objective next_byte_cross_entropy
    optimizer adamw
    learning_rate 0.003
    metric bits_per_byte
    memory ram <= 8 GiB, vram <= 4 GiB
    rewire every 100 steps, fraction 0.1
    model {
        input bytes
        context 8
        embedding 32
        hidden 256
        activation gelu
        output bytes
        density 0.5
    }
}
```

This example belongs to the legacy Python prototype. Run it from `evolve_p0`
with `..\.venv\Scripts\python.exe -u run.py --config ..\experiments\p1_sparse.evoconf`.

## 0.1 Kernbegriffe

- `experiment`: isolierter, reproduzierbarer Lauf.
- `models`: registrierte Modellvarianten, die verglichen werden.
- `runs` / `seed`: Anzahl und Startpunkt der reproduzierbaren Trainings-Seeds.
- `steps` / `sequence` / `batch`: Trainingsschritte und Byte-Batchform.
- `data` / `objective` / `optimizer` / `learning_rate` / `metric`: aktuell
  ausgewählte und in die Runtime übergebene Lernkonfiguration.
- `model`: Eingabe-/Ausgabeform, Byte-Kontext, Embedding, versteckte Größe,
  Aktivierung und Dichte maskierter Sparse-Verbindungen.
- Der Compiler leitet die Zwischenformen ab und prüft den Byte-Ein-/Ausgang
  sowie die unterstützte Aktivierung, bevor die Runtime gestartet wird.
- `rewire`: Häufigkeit und Anteil der Verbindungen, die neu gesetzt werden.
- `memory`: harte Obergrenzen, die vor und während des Laufs geprüft werden.

## Geplante Implementierung

1. Parser mit verständlichen Zeilenfehlern und Prüfung von Namen und Werten.
2. Typ-/Formprüfung für Byte-Tensoren und erste Schichten.
3. Modell-, Daten- und Trainingsblöcke in EvoLang ausdrücken.
4. Interpreter schrittweise von der Runtime-Konfiguration auf den Modellbau
   erweitern.
5. Erst nach Profiling: Compiler/IR und optimierte CPU-/GPU-Kernels.

## Noch offene Forschungsentscheidungen

Die Syntax ist ein Prototyp-Entwurf. Vor einer stabilen Sprachversion müssen
wir anhand echter Experimente entscheiden, ob EvoLang deklarativ bleibt, wie
Tensorformen und Datentypen geschrieben werden und welche Teile wirklich
Performance-kritisch sind. Sparse-Verbindungen in P1 testen zunächst die
Modellidee; die aktuelle Implementierung verwendet maskierte dichte Tensoren
und verspricht daher keinen Geschwindigkeitsvorteil.
