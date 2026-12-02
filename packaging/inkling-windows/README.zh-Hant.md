# 在 Windows 與 RX 7900 XTX 上執行 Inkling 2 Mini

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

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · 適用於 Windows x64 和 Radeon RX 7900 XTX。長文輸入的 WMMA Attention 預設關閉。

IQ4_NL，輸入 16,384 個 token，生成 1,000 個 token。每個設定均在暖機後對相同的兩個輸入各測一次，表中為平均值。

| 設定 | 輸入 (tok/s) | 生成 (tok/s) | 請求耗時 (秒) |
|---|---:|---:|---:|
| v0.2.0 | 1,334.74 | 50.27 | 32.17 |
| v0.2.1 (預設) | 1,405.37 | 50.11 | 31.61 |
| v0.2.1 (WMMA) | 1,536.54 | 50.20 | 30.59 |

在 RX 7900 XTX 與 Windows ROCm 上，預設關閉 WMMA 時，16K 輸入處理速度比 v0.2.0 **提升 5.29%**，平均請求時間**縮短 1.76%**。兩組測試輸入各生成 1,000 個詞元，預設設定下皆與 v0.2.0 完全一致。啟用 WMMA 後，貪婪解碼的輸出可能改變。 [16K benchmark](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.1/benchmarks/inkling-rocm/v0.2.1/speed.json)

在解壓縮目錄開啟 PowerShell，執行以下命令啟用 WMMA。新開的 PowerShell 使用預設設定。

```powershell
$env:INKLING_ATTN_DIRECT = '1'
$env:INKLING_ATTN_WMMA = '1'
.\chat.cmd "C:\models\Inkling-2-Mini-IQ4_NL.gguf"
```


## 用 ZIP 啟動聊天與測速

1. 從 [Windows 正式版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)下載 `inkling-rdna3-windows-gfx1100.zip`，在檔案總管中選取「全部解壓縮」，然後開啟解壓縮後的資料夾。
2. 準備 [ggml-org IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 或 [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) 的文字模型。使用 Unsloth 版時，請選擇 `Mainline_Support` 資料夾內的檔案，並將副檔名從 `.gguf_file` 改為 `.gguf`。模型可留在原來的位置。
3. 將 GGUF 拖曳到 **chat.cmd** 上。載入完成後，預設瀏覽器會開啟本機聊天頁面，上下文長度為 4,096 個 token。聊天時請保持主控台視窗開啟。結束時，在該視窗按 Ctrl+C 停止伺服器。
4. 測速前，請先關閉占用顯示記憶體的其他推論工作，再將同一個 GGUF 拖曳到 **bench.cmd** 上。視窗會顯示顯示卡名稱及 **tg768 生成速度（tok/s）**。暖機後，從上下文深度 0 開始，計時生成 768 個 token，共測一次。結果不含模型載入時間。自動執行時可設定 `INKLING_NO_PAUSE=1` 跳過按鍵等待。

需要 Windows x64、相容的 AMD 顯示卡驅動程式及 [Visual C++ x64 執行階段](https://aka.ms/vs/17/release/vc_redist.x64.exe)。ZIP 附有 ROCm 執行階段與 gfx1100 核心程式。發行頁面提供 ZIP 的 SHA-256，壓縮檔中的 `SHA256SUMS.txt` 列出各檔案的校驗值。

## 選擇顯示語言

啟動程式預設使用 Windows 的顯示語言。若要切換，請在解壓縮後的資料夾開啟 PowerShell，依下例執行，並換成自己的模型路徑。可選 `en`、`ja`、`zh-Hans` 與 `zh-Hant`，其他語言預設顯示英文。此設定只在目前的終端機工作階段生效。隨附的 llama.cpp 網頁介面及引擎診斷記錄保留上游版本的文字。可以直接用繁體中文提問。

```powershell
$env:INKLING_LANG = 'zh-Hant'
.\chat.cmd ".\model.gguf"
```

## 實測結果

壓縮檔預設啟用預填充運算融合。以 16,384 個輸入 token 各測量五次，IQ4_NL 的平均處理時間從 18.54 秒縮短至 13.53 秒，UD-Q4_K_M 從 18.54 秒縮短至 13.89 秒。聊天啟動器的上下文長度為 4,096 個 token。要比較兩種模式，請先在 PowerShell 中設定 `$env:INKLING_PP_FUSE = '0'`，再執行 CMD。設為 `'1'` 即可重新啟用。 [預填充測速結果與 16K 重現步驟](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm/prefill)

在 RX 7900 XTX 上，tg768 的五次測量取平均後，IQ4_NL 由官方 b12606 的 **46.55 tok/s** 提升至最佳化版本的 **54.53 tok/s**。Mainline_Support UD-Q4_K_M 由僅修正迴圈層縮放的 **48.63 tok/s** 提升至 **56.67 tok/s**。兩種 IQ4_NL 最佳化設定都答對了全部 25 道日文題。[測速資料與答案驗證](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm)

## 從原始碼建置

本版本會從此簽出目錄建置 `ggml-hip.dll`、`llama-server-impl.dll` 及採用 MIT 授權的 `nvfp4_hip.dll`。本機 DLL 和 ZIP 的雜湊值可能與發行檔案不同。

開啟 VS 2022 的 Developer PowerShell，備妥 x64 C++ 工具組、Windows SDK、CMake、Ninja、Git 與 64 位元 Python 3。在本次發行標籤所對應的原始碼根目錄執行下列命令。[AMD ROCm 10.0 安裝指南](https://rocm.docs.amd.com/en/docs-10.0.0/install/rocm.html)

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

`build.ps1` 使用 AMD Clang 為 gfx1100 建置 Release 版的 `llama.dll`、`ggml-hip.dll`、`llama-server-impl.dll`、`nvfp4_hip.dll`，並啟用 HIP Graph。`make_zip.py` 會與 b12606 啟動程式、測速工具和 ROCm 核心資料一起封裝。模型需另行準備。
