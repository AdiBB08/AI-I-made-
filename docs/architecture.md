# EvoLang Experimenter System Architecture

The experimenter system is a **two‑tier** architecture that separates the
**frontend** (EvoLang programs) from the **runtime** (code generation, model
execution, benchmarking, and resource monitoring).  Each tier is composed of
concrete modules that can be extended independently, which is crucial for the
planned addition of new network variants, sparse training, GPU back‑ends and
quantisation.

## 1. Top‑Level Overview

```
+---------------------------------------------------------------+
|                 EvoLang Experimenter System                   |
+---------------------------------------------------------------+
|  +-----------+  +-----------------+  +--------------------+ |
|  |  Frontend |  |  Compiler/Gen    |  |  Runtime / Runtime  |
|  |  Program  |  |  (C# .NET)       |  |  (Kernels, IO, VMS) |
|  +-----------+  +-----------------+  +--------------------+ |
+---------------------------------------------------------------+
```

* **Frontend** – The *EvoLang* language (described in `EVOLANG_SPEC.md`).
  Users write `.evo` programs that specify datasets, network topology, training
  hyper‑parameters and benchmarking directives.

* **Compiler / Code Generator** – The `EvoLang.Compiler` project parses the
  `.evo` source, performs semantic validation, and emits a self‑contained C#
  program (´Program.cs´) in a dedicated build folder.  The emitted code is
  purely .NET and does **not** rely on a Python runtime.  The generator
  supports:

  * Tensor declaration & constant initialisation.
  * Element‑wise ops (`add`, `relu`, `matmul`).
  * The fused `dense_relu` op.
  * Dataset directives (`dataset bytes`).
  * Training primitives (`train mlp`, `train byte_mlp`).
  * Inference primitives (`predict mlp`, `generate byte_mlp`).
  * Optional UI primitives.

* **Runtime** – The generated C# program contains the following
  *modules*: `TrainingKernel`, `ByteTrainingKernel`, `OptimizerKernel`, and
  the shared `Kernels` (SIMD‑accelerated vector operations).  Additional
  modules can be injected at compile‑time to provide new primitives.

  The runtime offers:

  * **Model persistence** – binary formats `EVOMLP1` and `EVOMODEL2`.
  * **Metrics output** – constructors emit formatted console lines
    (`TRAIN`, `EVAL`, `BENCH`).
  * **Resource monitoring** – process peak memory, CPU wall‑time and (when
    available) GPU metrics.

  All packaged programs are *self‑contained*; only the .NET runtime
  (minimal `net10.0` image) is required on the target machine.

## 2. Extension Points for Future Features

| Feature | Where to Extend | Notes |
|---------|----------------|-------|
| **New tensor ops** | `EvoSyntaxParser` / `SemanticValidator` | Add new AST node, semantic rules, kernel stub |
| **Sparse layers** | `EvoLang.Compiler` emits a sparse matrix format; add
  runtime kernels (`SparseMatMulKernel`) | Need CSR/COO representation |
| **Dynamic grow/prune** | Runtime class that wraps layer weights and
  modifies shapes; add logic to compile conditional execution paths |
| **Quantisation** | Add new `dtype` tokens (`fp16`, `bf16`, `int8`); compile-time
  type conversions in kernels |
| **GPU backend** | Add runtime layer that offloads kernels to a CUDA/OpenCL
  device; modify `Kernels.cs` to choose CPU or GPU back‑end |
| **Hybrid CPU/GPU** | Runtime can route large matmul to GPU, small ops stay
  on CPU |
| **Benchmark harness** | New script in `scripts/` that automates invocation of
  multiple experiments and aggregates CSV results |
| **Resource monitor** | Wrapper around `Process` and `dotnet‑trace` to collect
  CPU, memory, GPU, energy (if available)` |

## 3. Benchmark Procedure

1. **Setup** – Create a project‑wide `Directory.Build.props` that defines
   shared build configurations and common SDK references.
2. **Compile All Examples** – `dotnet build -c Release` for every generated
   example (`*.build/`).
3. **Run the Benchmarks** – For each compiled program:
   * Capture wall‑time using `time`.
   * Parse console output (look for lines starting with `BENCH`).
   * Record peak working set and CPU usage.
   * Optional: Save a profile (`dotnet-trace do --providers Microsoft-DotNetCore-Hosting`).
4. **Aggregate** – Use a simple Bash/PowerShell script that emits a CSV
   summarising: program name, iterations, wall‑time, average µs per op,
   flops per sec, peak memory, checksum.
5. **Reproducibility** – All experiments use deterministic seeds (passed
   as arguments) and the `--no-verify` and `--no-gpg-sign`
   flags are avoided.

For a quick start, the `scripts/run_benchmarks.sh` (see below) automates
steps 2‑4.

## 4. Resource Measurement

* **RAM & VRAM** – `Process.WorkingSet64` for main memory and
  `Process.PeakWorkingSet64` for peak RAM.  GPU memory can be queried with
  `NVIDIA Management Library` (NVML) via C# P/Invoke or external `nvidia-smi`.
* **CPU Time** – `TimeSpan` from process start to finish; for more
  fine‑grained metrics `dotnet‑counters` can be attached.
* **GPU Time** – If off‑loading to CUDA, capture kernel launch times via
  CUPTI.  For simplicity, the benchmark harness will run a small GPU
  workload and use `nvidia-smi --query-gpu` to sample utilisation.
* **Energy** – On supported hardware read IPMI or RAPL counters; the
  script will log these if available.
* **Instrumentation** – The generated code already prints a checksum and
  elapsed time for each `BENCH` directive; this is parsed by the helper
  script.

## 5. Sample Architecture Flow Diagram (ASCII)

```
+-----------------+        +----------------------+
|  EvoLang Parser | --->  |  Semantic Validator |
+-----------------+        +----------------------+
          |                               |
          v                               v
+-----------------+        +----------------------+
|  Code Generator | --->  |  Kernel Impl. (CPU)  |
+-----------------+        +----------------------+
          |                               |
          v                               v
+-----------------+        +----------------------+
|  .NET Exe Build | <---  |  Runtime Engine      |
+-----------------+        +----------------------+
          |
          v
+-----------------+
|  Experiment Run |
+-----------------+
```

The diagram illustrates the unidirectional data flow from source to
spectrum‑wide benchmark harness.

---

**Next steps**: Implement the batch script `run_benchmarks.sh` and a
resource‑monitor helper.  These will provide the foundation for the
unified benchmark procedure and the measurement system.
