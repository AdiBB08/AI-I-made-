# Experimentier- und Benchmark-Plan (Projekt EVOLVE)

Stand: 2026-12-04. Basis: vorhandener Code in `evolang_native/` — nichts
Neues wird erfunden, alles Benantte bezieht sich auf existierende Funktionen
bzw. klar benannte Erweiterungspunkte.

## 1. Was heute existiert (verifiziert im Code)

| Funktion | Ort | Status |
|---|---|---|
| Parser/Validator für `.evo` | `EvoLang.Compiler/EvoSyntaxParser.cs`, `Program.cs` (SemanticValidator) | vorhanden |
| Tensoren f32[1-2D], `add`, `matmul`, `relu`, `dense_relu` | CodeGenerator, Kernels (SIMD) | vorhanden |
| CPU-Benchmarks mit Latenz/Durchsatz/Allokationen/Checksum | `bench dense_relu/add/relu/matmul` → AppendBenchmark/AppendTensorBenchmark | vorhanden |
| `train mlp` (1 Hidden-Layer, handgeschriebene Backprop, AdamW) | TrainingKernel | vorhanden |
| `train byte_mlp` (Kontext→Byte, AdamW, Checkpoint save/resume inkl. Momente+Zufallszustand) | ByteTrainingKernel | vorhanden |
| `generate byte_mlp`, `chat byte_mlp`, Inferenz aus Checkpoint | ByteTrainingKernel | vorhanden |
| Metrik-Ausgaben: `TRAIN ... bpb`, `EVAL`, `BENCH ...`, `PROCESS peak_working_set_kb` | generierter Code | vorhanden |
| Windows-UI (Fenster, Labels, Textboxen, Buttons, Generieren-Knopf) | Ui*-Statements | vorhanden |
| Datensatz: `data/cs` (6 Minecraft-Python-Dateien), Split nach Dateien | LoadByteDataset | vorhanden |

## 2. Was fehlt (Erweiterungspunkte, noch nicht implementiert)

| Fehlend | Wo anzusetzen |
|---|---|
| Quantisierung (FP16/BF16/INT8) | neuer `dtype` im Parser + Kernel-Varianten |
| Sparsame Matrizen (CSR/COO) + Sparse-MatMul-Kernel | CodeGenerator + neuer Kernel |
| Dynamisches Wachsen/Beschneiden von Schichten | Runtime-Logik im generierten Trainingskern |
| GPU-Backend | austauschbare Kernel-Schicht (Spec, Entwicklungsschritt 5) |
| Allgemeines Autodiff | Spec Schritt 4 |
| Automatische Experiment-Auswahl / Adaptive Strategie | neues Statement `experiment` (Spec „Intended AI program shape") |

## 3. Netzwerk-Varianten A–F und wie sie auf bestehenden Code abgebildet werden

Alle Varianten nutzen das **existierende** `train byte_mlp` mit festem
Daten-Split (`data/cs`, train_fraction 0.9, seed 42), identischen Schritten
und Seeds — nur die Architektur-Parameter ändern sich. Das garantiert
faire, reproduzierbare Vergleiche auf vorhandener Hardware.

| Variante | Beschreibung | Umsetzung heute |
|---|---|---|
| A | Volle Verbindung, Referenz | `context 8 hidden 256` (wie `byte_cs.evo`) |
| B | 75 % Verbindungen | noch nicht möglich → benötigt Sparse-Support; **Übergangslösung**: kleineres `hidden` (192 ≈ 75 % Parameter) |
| C | 50 % Verbindungen | Übergangslösung: `hidden 128` |
| D | dynamisches Wachsen | noch nicht möglich → Erweiterungspunkt Runtime |
| E | Wachsen + Beschneiden | noch nicht möglich → Erweiterungspunkt Runtime |
| F | eigene Architektur | frei wählbar innerhalb der vorhandenen Parameter |

**Schutz vor Scheinverbesserungen:** Jede Variante wird mit identischem
Seed, identischem Split und identischer Schrittzahl trainiert; Vergleichs-
metrik ist `final_test_bpb` aus der vorhandenen `TRAIN`-Ausgabe plus die
Bigram-Baseline (`bigram_test_bpb`), die der Compiler schon mitliefert.

## 4. Einheitliche Benchmark-Prozedur

1. Kompilieren: `evolang run <programm>.evo` (erzeugt Release-Build und startet).
2. Erfassen der Konsolenausgaben: `TRAIN`, `EVAL`, `BENCH`, `PROCESS`-Zeilen.
3. Mind. 3 Wiederholungen pro Messung; Median melden.
4. Aggregate in `benchmarks/results/<name>.csv` schreiben (Skript unten).
5. Checksum-Feld der `BENCH`-Zeilen vergleichen — Abweichung = Ergebnis
   nicht beobachtbar → Messung verwerfen.

## 5. Ressourcenmessung (RAM/CPU/GPU)

* **RAM:** vorhanden — `PROCESS peak_working_set_kb` im generierten Code;
  ergänzend `Process.WorkingSet64`-Delta in den `TRAIN`-Zeilen (`rss_delta_kb`).
* **CPU-Zeit:** Stoppuhr im generierten Code (`elapsed_ms`); systemweit
  optional `dotnet-counters` oder Windows-Leistungsindikator.
* **GPU:** aktuell kein GPU-Pfad im Compiler → GPU-Messung entfällt, bis das
  GPU-Backend existiert (Spec Schritt 5). Kein Kauf, kein Cloud-Dienst.
* **Energie:** nicht messbar ohne Zusatzhardware → aus dem Auftrag
  zurückgestellt.

## 6. Prioritätenliste

1. **Benchmark-Läufer** (`scripts/run_benchmarks.sh`) — nur vorhandene
   Programme aufrufen und CSV schreiben. Kein Compiler-Eingriff.
2. **Varianten-Run A + Übergangs-B/C** (hidden 256/192/128) auf `data/cs` —
   erste echte Vergleichstabelle aus vorhandenen Mitteln.
3. **Messprotokoll** dokumentieren (diese Datei + `docs/architecture.md`).
4. Erst nach deiner Zustimmung: Sparse-Support im Compiler (Voraussetzung
   für echte Varianten B/C/D/E).
5. Danach: Quantisierung, dann GPU-Backend — in dieser Reihenfolge,
   weil Sparse zuerst die Parameterfrage beantwortet.
