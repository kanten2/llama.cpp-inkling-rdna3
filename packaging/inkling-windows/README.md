# Inkling 2 Mini for Windows and RX 7900 XTX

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

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · Windows x64 · Radeon RX 7900 XTX. Long-prompt WMMA Attention is included and defaults to off.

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


## Use the ZIP

1. Download `inkling-rdna3-windows-gfx1100.zip` from the [v0.2.3 Windows release](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3). In Explorer, choose **Extract All** and open the extracted folder.
2. Use your own text model: [ggml-org IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) or [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support). For the latter, rename the downloaded `.gguf_file` to `.gguf`. The model can stay in its own directory.
3. Drop the model onto **chat.cmd**. After loading, the launcher opens the chat in your default browser at the loopback address printed in the console. Leave the console open while chatting. Press Ctrl+C in it to stop the server and free VRAM. This is a text chat with a 4,096-token context.
4. To measure generation speed, close other GPU inference sessions and drop the same file onto **bench.cmd**. It prints the selected GPU and **tg768 in tok/s**, then waits for a keypress. Each invocation runs llama-bench's warm-up and one timed 768-token generation at depth zero. Model loading is outside the reported rate. For automation, set `INKLING_NO_PAUSE=1`.

The launchers select one RX 7900 XTX, use HIP Graphs and enable the optional four-wave IQ4_NL gate/up dispatch when the weights and shape match. The Unsloth model uses its own kernel path. This package includes the gfx1100 ROCm runtime and kernels. The host supplies Windows x64, a compatible AMD graphics driver and the [Microsoft Visual C++ x64 runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe). A Python installation and ROCm development tools are only needed for building the package. The published ZIP checksum is on the release page. Its `SHA256SUMS.txt` covers the files inside it.

## Choose a language

Both launchers follow the Windows display language. To choose English explicitly, open PowerShell in the extracted folder and use the example below. Other accepted values are `ja`, `zh-Hans` and `zh-Hant`. Unrecognized languages use English. The setting applies to this terminal session. The bundled llama.cpp web interface and engine diagnostics retain their upstream wording. Write your question in the language you want to use.

```powershell
$env:INKLING_LANG = 'en'
.\chat.cmd ".\model.gguf"
```

The ZIP enables prefill fusion by default. In five-run tests with 16,384 input tokens, IQ4_NL took 13.53 s with fusion on and 18.54 s with it off. UD-Q4_K_M took 13.89 s and 18.54 s, respectively. The chat launcher uses a 4,096-token context. To compare modes, set `$env:INKLING_PP_FUSE = '0'` in PowerShell before launching the CMD, or set it to `'1'` to enable fusion again. [Prefill benchmarks and 16K reproduction steps](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm/prefill)

In the five-run tg768 benchmarks, IQ4_NL reached **54.53 tok/s** versus **46.55** with official b12606. Mainline_Support UD-Q4_K_M reached **56.67 tok/s** versus **48.63** with the loop-scale fix alone. Both optimized IQ4_NL settings answered **25/25 Japanese questions** correctly. [Measurements and answer checks](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm)

## Build and package from source


Open **Developer PowerShell for VS 2022** with the x64 C++ toolset, Windows SDK, CMake, Ninja and Git available. Use 64-bit Python 3 for packaging. Start at the root of a checkout of this repository at the release tag. Put build dependencies and outputs in a new directory. The commands below use [AMD's ROCm 10.0 wheel index](https://rocm.docs.amd.com/en/docs-10.0.0/install/rocm.html) and the [official b12606 Windows ROCm release](https://github.com/ggml-org/llama.cpp/releases/tag/b12606).

```powershell
$work = (New-Item -ItemType Directory ../inkling-windows-build).FullName
$sdk = Join-Path $work 'sdk'
python -m pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ --target $sdk "rocm[libraries,devel,device-gfx1100]==10.0.0"
$dev = Join-Path $sdk '_rocm_sdk_devel'
$official = Join-Path $work 'official'
$upstreamZip = Join-Path $work 'upstream.zip'
Invoke-WebRequest 'https://github.com/ggml-org/llama.cpp/releases/download/b12606/llama-b12606-bin-win-rocm-10.0-x64.zip' -OutFile $upstreamZip
if ((Get-FileHash $upstreamZip).Hash -ne '59b1f689c5bd2a2c820ae6c2944602b6d265248091d94818d6f97b95a5e7b242') { throw 'Official b12606 ZIP checksum mismatch' }
Expand-Archive -LiteralPath $upstreamZip -DestinationPath $official
$build = Join-Path $work 'build'
.\packaging\inkling-windows\build.ps1 -DevelopmentSdk $dev -BuildDir $build
python packaging/inkling-windows/make_zip.py --official $official --build-bin "$build/bin" --sdk $sdk --development-sdk $dev --output "$work/inkling-rdna3-windows-gfx1100.zip"
Get-FileHash "$work/inkling-rdna3-windows-gfx1100.zip" -Algorithm SHA256
```

The build compiles `llama.dll`, `ggml-hip.dll`, `llama-server-impl.dll`, and the MIT-licensed `nvfp4_hip.dll` from this checkout with AMD Clang for gfx1100. The packager uses the b12606 server launcher and benchmark executables and the ROCm 10.0 gfx1100 BLAS libraries and kernel data. The released ZIP keeps the runtimes used in the quality gate. Locally built DLLs and ZIPs can have different hashes. Model files are supplied separately.

## Optional DFlash 2

This source-built candidate supports Inkling 2 Mini DFlash 2 on Windows RX 7900 XTX. The tested configuration uses UD-Q4_K_M and the Inkling 2 Mini Q8_0 DFlash 2 draft. Keep `runtime/bin` and `runtime/.kpack` in their packaged locations.

Enabling DFlash 2 can change some output tokens compared with normal decode because of differences in computation order. Disable DFlash 2 when identical output to normal decode is required. This does not guarantee identical output across different GPUs or builds.

From the extracted package directory, enable DFlash 2 with:

```powershell
Set-Location .\runtime\bin
$env:INKLING_PP_FUSE = '1'
$env:GGML_HIP_IQ4_GATE4 = '1'
$env:GGML_HIP_DISABLE_SCALE_ADD_FUSION = '1'
.\llama-server.exe -m "C:\models\Inkling-2-Mini-UD-Q4_K_M.gguf" `
    --spec-type draft-dflash2 --spec-draft-model "C:\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf" `
    --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-device ROCm0 --spec-draft-ngl 99 `
    --device ROCm0 -ngl 99 -c 5120 -b 512 -ub 512 -np 1 -ctk f16 -ctv f16 -fa on `
    --no-warmup --host 127.0.0.1 --offline
```

For a context larger than about 13,000 tokens with DFlash 2 on a 24 GB GPU, add `--spec-draft-n-ubatch 64`. Without it, the server can run out of VRAM without an error and prefill becomes about 7× slower (see the release notes). With it, DFlash 2 prefill at `-c 5120` is about 1–1.5% slower.

To disable it, stop the server and restart with `--spec-type none`, removing all `--spec-draft-*` arguments. From the same `runtime/bin` directory:

```powershell
.\llama-server.exe -m "C:\models\Inkling-2-Mini-UD-Q4_K_M.gguf" `
    --spec-type none --device ROCm0 -ngl 99 -c 5120 -b 512 -ub 512 -np 1 `
    -ctk f16 -ctv f16 -fa on --no-warmup --host 127.0.0.1 --offline
```

The `chat.cmd` default uses normal decode. See [release notes and known issues](RELEASE-NOTES.md).
