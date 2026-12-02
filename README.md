# Inkling 2 Mini on Windows ROCm

**[Download v0.2.3 / v0.2.3 ダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)** · Windows gfx1100

## v0.2.3: faster MoE projections for DFlash 2 verification and prefill

Tested on **AMD Radeon RX 7900 XTX, Windows 11, normal clocks**, with Inkling-2-Mini-UD-Q4_K_M and the Q8_0 DFlash 2 draft (draft maximum 7). Batch 1, greedy decoding, F16 KV, Flash Attention on, batch/ubatch 512, **512-token output limit**, prompt cache off. Every comparison ran the published v0.2.2 ZIP (SHA-256 checked) and v0.2.3 in the same session, alternating their order.

What changed (from rdna-nvfp4-gemv v1.12.0, bundled as `nvfp4_hip.dll`):

- **Grouped Down**: NVFP4 expert Down projection for DFlash 2 verification widths 2–8. Bit-identical to the v0.2.2 path.
- **Grouped Gate+Up**: NVFP4 expert Gate+Up projection for DFlash 2 verification width 8, with the expert scale and SiTU fused.
- **FP16 Routed Split-K**: NVFP4 expert Gate+Up and Down for 512-token prefill ubatches (FP16 inputs, FP32 accumulation, 4 waves).

Results (only passing generations are timed; length-limited outputs are counted separately):

| Measurement | Condition | Pass rate | v0.2.3 vs v0.2.2 |
|---|---|---:|---:|
| DFlash 2 decode | 12 scored Python/Japanese tasks (inputs 469–506 / 4,059–4,094 tokens), context 5,120, 24 paired server launches | 288/288 each, 0 truncated | **+5.67%** median (95% CI +5.36 to +6.13%) |
| Normal-decode prefill | retrieval prompts, context 17,408, 3 paired blocks | all passed | **1,024 tokens +14.46%, 4,096 +12.24%, 16,384 +10.71%** |
| DFlash 2 prefill | retrieval prompts, context 5,120, 6 paired server launches | 24/24 each, 0 truncated | **1,024 tokens +14.80%** (95% CI +14.16 to +15.29%), **4,096 +12.93%** (+12.61 to +13.15%) |

DFlash 2 decode medians per launch were 164.6–169.2 tok/s for v0.2.2 and 174.5–178.8 tok/s for v0.2.3 on these tasks. These are throughput figures for these scored tasks, not a general speed guarantee.

**With Grouped Gate+Up or FP16 Routed Split-K enabled, output can differ in part from v0.2.2.** In the 8,192/16,384-token retrieval checks, 3 of 4 outputs per length had identical token IDs; the remaining one differed only in JSON whitespace and both answers were correct. In the DFlash 2 prefill check at context 5,120, 18 of 24 paired outputs were identical; the other 6 (one Japanese 1,024-token prompt) differed in the same way. In the DFlash 2 decode comparison, all 288 paired outputs of the 12 scored tasks had identical token IDs. All scored tasks passed in both versions.

To return to the v0.2.2 computation, stop the server, set all three switches to `0` in the same PowerShell, and start it again. A fresh shell uses the new paths.

```powershell
$env:INKLING_GROUPED_DOWN = '0'      # DFlash 2 verification, Down
$env:INKLING_GROUPED_GATE_UP = '0'   # DFlash 2 verification, Gate+Up
$env:INKLING_PREFILL_SPLIT_K = '0'   # 512-token prefill, Gate+Up and Down
```

`chat.cmd` still uses normal decode by default; DFlash 2 stays opt-in.

### Known issue: DFlash 2 with a large context on 24 GB

With DFlash 2 enabled and the default draft batch, a large `-c` can exceed VRAM. Windows then moves part of the memory to system RAM without an error, and prefill becomes about 7× slower. On the test PC (other applications using about 2.3 GB of VRAM), `-c 13312` was normal and `-c 14336` or larger was slow; the boundary depends on what else uses the GPU. v0.2.2 behaves the same way. Normal decode was not affected up to `-c 17408`.

| v0.2.2, DFlash 2, 4,096-token prefill | `-c` 5,120–13,312 | `-c` 14,336–17,408 |
|---|---:|---:|
| Prefill time | 2.74–2.79 s | 18.9–19.3 s |
| Server memory moved to system RAM | about 0.2 GB | 1.8–2.1 GB |

Workaround: add `--spec-draft-n-ubatch 64`. It reduces the draft compute buffer from 813 MiB to 102 MiB. At `-c 17408` this restored prefill (6.58× faster than without it in paired runs) and decode (1.15×), generated the same token IDs on 16/16 prompts, and passed the 12 scored tasks plus 8/8 retrieval prompts of 8,192 and 16,384 tokens in both v0.2.2 and v0.2.3. At `-c 5120` it costs about 1–1.5% of DFlash 2 prefill speed. The engine's memory fit does not count the draft model; this is the cause and is not fixed in v0.2.3.

## v0.2.2: optional DFlash 2, scored generation check

Tested on **AMD Radeon RX 7900 XTX, Windows 11**, using Inkling-2-Mini-UD-Q4_K_M and the Q8_0 DFlash 2 draft. Python and Japanese scored tasks: **12 cases x 2 repetitions per mode**, with 512/4096 input-token budgets (actual inputs 469–506 / 4059–4094 tokens), Batch 1, greedy decoding, a **512-token output limit**, and natural EOS. Context 5120, prefill batch/ubatch 512, F16 KV, Flash Attention on, normal clocks; DFlash draft maximum 7. Both modes passed **24/24** generations.

**Median speed of passing generations: normal decode 50.97 tok/s → DFlash 2 164.76 tok/s.** This is decode throughput on these scored tasks, not prefill, loading time, or a general speed guarantee. Generated answers were 58–294 tokens long. Complete background paragraphs and the final task were preserved. The GGUF chat template used numeric reasoning_effort=0 and an explicit assistant text-response header. Failed or length-limited outputs are excluded from speed statistics but retained in pass-rate denominators. Two alternating execution blocks were used.

All 24 paired outputs had identical generated token IDs in this check. **Enabling DFlash 2 can produce output that differs in part from normal decode.** Divergence has already been observed on long inputs. This small scored check does not remove that known issue. Disable it with `--spec-type none` and remove all `--spec-draft-*` arguments. `chat.cmd` continues to default to normal decode.

Earlier approximately 174 tok/s figures from repetitive/unscored raw prompts are historical diagnostics, not release performance evidence. The previous v0.2.1 measurements below, where present, are separate historical benchmarks and do not describe this DFlash 2 check. No experimental divergence-alignment or residual-mix patch is included.

> **Performance evidence withdrawn (2026-12-01):** Earlier DFlash 2 throughput figures from raw 512/4096-token Japanese/Python prompts, including approximately 174 tok/s, measured repetitive or unscored output. They are historical diagnostics, not evidence of useful-answer speed. Do not use those figures or the associated DFlash 2 charts in release claims. A replacement benchmark scores answers before including timings. This does not invalidate separate fixed-input kernel measurements.

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

The source-built DFlash 2 candidate supports enabling or disabling speculative decoding. DFlash 2 can produce different output tokens from normal decode because of differences in computation order. Disable it when matching normal decode is required: stop the server and restart with `--spec-type none`, removing all `--spec-draft-*` arguments.
[Commands](packaging/inkling-windows/README.md#optional-dflash-2) · [Known issues](packaging/inkling-windows/RELEASE-NOTES.md). This candidate is separate from the existing public v0.2.1 release and excludes experimental decode-alignment patches.

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · Windows x64 · Radeon RX 7900 XTX. Long-prompt WMMA Attention is included and defaults to off.

![Inkling 2 Mini v0.2.0 / v0.2.1 · RX 7900 XTX](benchmarks/inkling-rocm/charts/inkling-rdna3-v0.2.1-en.png)

IQ4_NL, 16,384 input tokens and 1,000 generated tokens. Each configuration ran the same two prompts once each. Values are means of warm requests.

| Mode | Prefill (tok/s) | Decode (tok/s) | Request (s) |
|---|---:|---:|---:|
| v0.2.0 | 1,334.74 | 50.27 | 32.17 |
| v0.2.1 (Default) | 1,405.37 | 50.11 | 31.61 |
| v0.2.1 (WMMA) | 1,536.54 | 50.20 | 30.59 |

On RX 7900 XTX with Windows ROCm, default prefill throughput improved **5.29%** over v0.2.0. Mean request time fell **1.76%**. Both default runs matched all 1,000 generated tokens from v0.2.0. Opt-in WMMA can change greedy outputs. [16K benchmark](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.1/benchmarks/inkling-rocm/v0.2.1/speed.json)

To enable WMMA, run these commands in PowerShell from the extracted ZIP folder. A fresh shell uses the defaults.

```powershell
$env:INKLING_ATTN_DIRECT = '1'
$env:INKLING_ATTN_WMMA = '1'
.\chat.cmd "C:\models\Inkling-2-Mini-IQ4_NL.gguf"
```


ZIP and source build guides · [English](packaging/inkling-windows/README.md) · [日本語](packaging/inkling-windows/README.ja.md) · [简体中文](packaging/inkling-windows/README.zh-Hans.md) · [繁體中文](packaging/inkling-windows/README.zh-Hant.md)

## What the fork optimizes

During prefill, the GPU reads the prompt before generating its answer. This fork copies Inkling's relative-position bias values directly into the layout needed for attention, saving an intermediate copy. During generation, it combines GPU operations for row clipping and convolution and reuses results shared by multiple layers. For IQ4_NL, the ZIP also enables a four-wave GPU kernel for the routed experts' gate and up projections. [Optimization and profiling notes](benchmarks/inkling-rocm/README.md)

## Measured results

### Prompt processing (prefill)

The chart compares fusion off and on within the same build for each GGUF. Input throughput increased **36.9% for IQ4_NL** and **33.5% for UD-Q4_K_M** at 16,384 tokens. At 4,096 tokens the gains were 11.6% and 10.7%, respectively. [Raw timings, answer checks and reproduction steps](benchmarks/inkling-rocm/prefill/README.md)

![16,384-token input throughput in tokens/s, fusion off to on. IQ4_NL 884.48 to 1,210.57. UD-Q4_K_M 883.90 to 1,179.72.](benchmarks/inkling-rocm/charts/prefill.png)

### Token generation (decode)

The earlier IQ4_NL decode benchmark compares the official b12606 distribution with the fork's eight- and four-wave modes. Values below are five-run means in tokens/s, with HIP Graphs enabled. The pp512 row was measured before the prefill change.

![IQ4_NL generation speed at tg768 in tokens/s. Official b12606 46.55, optimized eight waves 53.34, optimized four waves 54.53.](benchmarks/inkling-rocm/charts/decode.png)

| Workload | Official b12606 | Optimized, 8 waves | Optimized, 4 waves |
|---|---:|---:|---:|
| Process a 512-token prompt (pp512) | 1,557.49 | 1,557.21 | 1,556.51 |
| Generate 128 tokens (tg128) | 46.00 | 52.94 | 54.16 |
| Generate 768 tokens (tg768) | 46.55 | 53.34 | **54.53** |

[Benchmark commands, raw JSON and standard deviations](benchmarks/inkling-rocm/llama-bench-b12606/README.md)

**Answer checks.** Both optimized modes answered **25/25** Japanese questions correctly. Each question ran once per mode. Completing all 25 answers took 430.55 s with eight waves and 365.76 s with four. The four-wave run generated 13.3% fewer tokens, which also contributed to the shorter time. [Questions, recorded answers and grading instructions](benchmarks/inkling-rocm/quality/README.md)

**Unsloth Mainline_Support UD-Q4_K_M.** On the same GPU, tg768 rose from **48.63 to 56.67 tokens/s (+16.54%)** with the default optimizations. All three builds in this comparison included the upstream looped expert-scale fix (#32704) and scored 5/5 on the answer checks. This GGUF uses a different weight format for the gate and up projections. Logs showed zero four-wave kernel activations in the five runs with the option enabled. [UD-Q4_K_M benchmark, kernel logs and reproduction steps](benchmarks/inkling-rocm/ud-q4km-pr32704/README.md)

## Use the Windows ZIP

You need Windows x64, a Radeon RX 7900 XTX with a compatible AMD driver, and the Visual C++ x64 runtime. The ZIP includes the ROCm runtime. [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe)

1. Download `inkling-rdna3-windows-gfx1100.zip` and choose **Extract All** in Explorer. The release also includes the ZIP's SHA-256 checksum. [Download v0.2.3 for Windows](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)
2. Download a compatible Inkling 2 Mini text model separately. For the Unsloth version, choose the file in `Mainline_Support` and rename its extension from `.gguf_file` to `.gguf`. [IQ4_NL model](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) · [Unsloth UD-Q4_K_M model](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support)
3. Drag the GGUF onto **`chat.cmd`**. Once the model loads, your default browser opens a local text chat with a 4,096-token context. Keep the console open while chatting.
4. To check speed, press **Ctrl+C in the chat console** to stop the server, then drag the same GGUF onto **`bench.cmd`**. It prints the GPU name and the speed of one timed 768-token generation after warm-up.

Both launchers use your Windows display language. The four guides above cover language selection and building the ZIP from source.

## About the upstream llama.cpp project

This fork is based on ggml-org's **llama.cpp b12606**. The following resources belong to the original project.

- **Tools and development.** The upstream documentation covers the CLI, server, Docker, Android, multi-GPU setups and other platforms. [Upstream documentation index](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#documentation)
- **Contributing to ggml-org/llama.cpp.** The original maintainers explain how they review pull requests and grant roles in their repository. [Upstream contributing guide](https://github.com/ggml-org/llama.cpp/blob/b12606/CONTRIBUTING.md)
- **Acknowledgements and licenses.** The original project credits the libraries used by llama.cpp. The Windows ZIP includes third-party notices in its `licenses/` folder. [Upstream acknowledgements](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#acknowledgements) · [llama.cpp license](LICENSE)
