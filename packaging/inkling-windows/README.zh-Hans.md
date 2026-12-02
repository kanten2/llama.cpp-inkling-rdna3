# 在 Windows 和 RX 7900 XTX 上运行 Inkling 2 Mini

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

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · 适用于 Windows x64 和 Radeon RX 7900 XTX。长文本输入的 WMMA Attention 默认关闭。

IQ4_NL，输入 16,384 个 token，生成 1,000 个 token。每个配置均在预热后对相同的两个输入各测一次，表中为平均值。

| 配置 | 输入 (tok/s) | 生成 (tok/s) | 请求耗时 (秒) |
|---|---:|---:|---:|
| v0.2.0 | 1,334.74 | 50.27 | 32.17 |
| v0.2.1 (默认) | 1,405.37 | 50.11 | 31.61 |
| v0.2.1 (WMMA) | 1,536.54 | 50.20 | 30.59 |

在 RX 7900 XTX 和 Windows ROCm 上，默认关闭 WMMA 时，16K 输入处理速度比 v0.2.0 **提高 5.29%**，平均请求耗时**缩短 1.76%**。两个测试输入各生成 1,000 个词元，在默认设置下均与 v0.2.0 完全一致。启用 WMMA 后，贪心解码的输出可能改变。 [16K benchmark](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.1/benchmarks/inkling-rocm/v0.2.1/speed.json)

在解压目录打开 PowerShell，执行以下命令启用 WMMA。新开的 PowerShell 使用默认设置。

```powershell
$env:INKLING_ATTN_DIRECT = '1'
$env:INKLING_ATTN_WMMA = '1'
.\chat.cmd "C:\models\Inkling-2-Mini-IQ4_NL.gguf"
```


## 用 ZIP 启动聊天和测速

1. 从 [Windows 正式版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)下载 `inkling-rdna3-windows-gfx1100.zip`，在文件资源管理器中选择“全部解压缩”，然后打开解压后的文件夹。
2. 准备 [ggml-org IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 或 [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) 的文本模型。使用 Unsloth 版时，请选择 `Mainline_Support` 文件夹中的文件，并将扩展名从 `.gguf_file` 改为 `.gguf`。模型可以放在原来的位置。
3. 将 GGUF 拖到 **chat.cmd** 上。加载完成后，默认浏览器会打开本地聊天页面，上下文长度为 4,096 个 token。聊天期间请保持控制台窗口打开。结束时，在该窗口按 Ctrl+C 停止服务器。
4. 测速前，请先关闭占用显存的其他推理任务，再将同一个 GGUF 拖到 **bench.cmd** 上。窗口会显示显卡名称和 **tg768 生成速度（tok/s）**。预热后，从上下文深度 0 开始，计时生成 768 个 token，共测一次。结果不含模型加载时间。自动运行时可设置 `INKLING_NO_PAUSE=1` 跳过按键等待。

需要 Windows x64、兼容的 AMD 显卡驱动程序和 [Visual C++ x64 运行库](https://aka.ms/vs/17/release/vc_redist.x64.exe)。ZIP 自带 ROCm 运行库和 gfx1100 内核。发布页面提供 ZIP 的 SHA-256，压缩包中的 `SHA256SUMS.txt` 列出了各文件的校验值。

## 选择显示语言

启动器默认使用 Windows 的显示语言。要切换语言，请在解压目录打开 PowerShell，按下例运行，并替换模型路径。可选值为 `en`、`ja`、`zh-Hans` 和 `zh-Hant`，其他语言默认显示英文。此设置仅在当前终端会话中生效。随附的 llama.cpp 网页界面和引擎诊断日志保留上游版本的文字。可以直接用简体中文提问。

```powershell
$env:INKLING_LANG = 'zh-Hans'
.\chat.cmd ".\model.gguf"
```

## 实测结果

压缩包默认启用预填充算子融合。对 16,384 个输入 token 各测量五次，IQ4_NL 的平均处理时间从 18.54 秒降至 13.53 秒，UD-Q4_K_M 从 18.54 秒降至 13.89 秒。聊天启动器的上下文长度为 4,096 个 token。要对比两种模式，请先在 PowerShell 中设置 `$env:INKLING_PP_FUSE = '0'`，再运行 CMD。设为 `'1'` 即可重新启用。 [预填充测速结果与 16K 复现步骤](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm/prefill)

在 RX 7900 XTX 上，tg768 的五次测量均值如下。IQ4_NL 从官方 b12606 的 **46.55 tok/s** 提高到优化版的 **54.53 tok/s**。Mainline_Support UD-Q4_K_M 从仅修复循环层缩放的 **48.63 tok/s** 提高到 **56.67 tok/s**。两种 IQ4_NL 优化设置都答对了全部 25 道日语题。[测速数据与答案验证](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm)

## 从源码构建

本版本会从此检出目录构建 `ggml-hip.dll`、`llama-server-impl.dll` 和采用 MIT 许可的 `nvfp4_hip.dll`。本地 DLL 和 ZIP 的哈希值可能与发行文件不同。

打开 VS 2022 的 Developer PowerShell，准备 x64 C++ 工具集、Windows SDK、CMake、Ninja、Git 和 64 位 Python 3。在本次发布标签对应的源码根目录运行以下命令。[AMD ROCm 10.0 安装指南](https://rocm.docs.amd.com/en/docs-10.0.0/install/rocm.html)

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

`build.ps1` 使用 AMD Clang 为 gfx1100 编译 Release 版的 `llama.dll`、`ggml-hip.dll`、`llama-server-impl.dll`、`nvfp4_hip.dll`，并启用 HIP Graph。`make_zip.py` 会与 b12606 启动程序、测速工具和 ROCm 内核数据一起打包。模型需单独准备。
