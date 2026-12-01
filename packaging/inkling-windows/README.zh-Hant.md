# 在 Windows 與 RX 7900 XTX 上執行 Inkling 2 Mini

## v0.2.2：DFlash 2（可選）

[下載Windows ZIP](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)。預設仍為一般解碼；無須從原始碼建置。解壓後停止已執行的伺服器，從ZIP目錄執行以下PowerShell命令（替換模型路徑）。停用時，停止伺服器，改用`--spec-type none`並移除所有`--spec-draft-*`參數後重新啟動。

```powershell
# Run from the fully extracted ZIP folder; replace the model paths.
Set-Location .\runtime\bin
$env:INKLING_PP_FUSE = '1'
$env:GGML_HIP_IQ4_GATE4 = '1'
$env:GGML_HIP_DISABLE_SCALE_ADD_FUSION = '1'
.\llama-server.exe -m "C:\models\Inkling-2-Mini-UD-Q4_K_M.gguf" `
    --spec-type draft-dflash2 --spec-draft-model "C:\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf" `
    --spec-draft-n-max 7 --spec-draft-n-min 0 --spec-draft-device ROCm0 --spec-draft-ngl 99 `
    --device ROCm0 -ngl 99 -c 5120 -b 512 -ub 512 -np 1 -ctk f16 -ctv f16 -fa on `
    --no-warmup --host 127.0.0.1 --port 8080 --offline
```

### 下載草稿模型

從[maternion/Inkling-2-Mini-DFlash2-GGUF](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF)下載[Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf（約538 MB）](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/resolve/99bde2f1a9da85b636037de946040c4c98623f08/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf?download=true)。連結固定至實測使用的版本`99bde2f1a9da85b636037de946040c4c98623f08`。另外儲存檔案，並將路徑傳給`--spec-draft-model`。

SHA-256：`fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168`。可執行`Get-FileHash -Algorithm SHA256 "C:\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"`核對。

這是第三方量化並發布的模型，不是本分支自行製作或重新散布的模型。發布者的[模型卡](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF#license)標示**Apache-2.0**；請遵守原發布者的授權及署名要求。目標模型亦須另外下載，Windows ZIP不包含模型。

### 啟動命令中的環境變數

| 變數 | 用途及是否必要 |
| --- | --- |
| `INKLING_PP_FUSE=1` | 啟用Inkling預填充位置偏置／遮罩融合；啟動時可選，為重現實測設定請設為1。 |
| `GGML_HIP_IQ4_GATE4=1` | 選擇IQ4_NL gate/up的4-wave路徑；可選，**對本次UD-Q4_K_M測量不生效**，保留僅為記錄原測量環境。 |
| `GGML_HIP_DISABLE_SCALE_ADD_FUSION=1` | 停用SCALE＋ADD融合，分別執行；並非啟動DFlash 2的必要設定，但重現實測運算設定時應維持1。 |

四份一般／DFlash 2評分執行日誌中，`IQ4_NL gate/up: using 4 waves`啟用標記均為0次，四份均有預填充融合標記。程式碼亦將gate4限定於`GGML_TYPE_IQ4_NL`，它不是本次UD-Q4_K_M加速的來源。[適用條件](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.2/ggml/src/ggml-cuda/mmvq.cu#L1366-L1382)

### PowerShell環境繼承與連線位址

`$env:`設定適用於目前的PowerShell及其子處理程序。在相同視窗啟動`chat.cmd`會繼承環境，但啟動器會把gate4及disable-scale-add重新設為1，只有`INKLING_PP_FUSE`未設定時才設為1。因此既有的`INKLING_PP_FUSE=0`會保留。從開始功能表獨立開啟新的PowerShell可回到啟動器的標準設定；在已修改的視窗執行`pwsh`仍會繼承環境。這些命令不會將變數永久寫入使用者或系統設定。

伺服器顯示開始監聽後，在瀏覽器開啟**[http://127.0.0.1:8080](http://127.0.0.1:8080)**。此位址僅供本機存取；若變更`--port`，URL也須使用相同連接埠。`chat.cmd`會自動開啟瀏覽器。

### 加速效果取決於內容

DFlash 2的效果取決於目標模型接受草稿token的比例。**對話文字的提升可能小於程式碼。** 已公布的程式碼／結構化日語任務不代表對話效能，不能保證每個提示都有約3.2倍速度。

### 測量條件與注意事項

RX 7900 XTX、Windows 11、一般時脈；Inkling-2-Mini-UD-Q4_K_M和Q8_0草稿（最大寬度7）。Python／日語12項評分任務×每模式2次，均通過24/24。合格輸出的速度中位數：**50.97 → 164.76 tok/s**。輸入約500／4,100 token（實際469–506／4,059–4,094），輸出上限512，實際58–294，自然結束。Batch 1、greedy、上下文5120、F16 KV、Flash Attention開啟。範本中設定數值`reasoning_effort=0`並明確加上回答標頭`<|message_model|><|content_text|>`。錯誤或截斷回答不計入速度，但保留在合格率分母中；兩輪交替執行。

**DFlash 2開啟後，輸出可能與一般解碼不同。** 本次24組token ID完全一致，但長輸入已有分歧紀錄；如要求相同輸出請停用。此速度不含輸入處理，不保證開啟推理或長輸出的加速，也不能與舊tg768的56.67 tok/s直接比較。[原始資料](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/scored-benchmark.json)

從原始碼建置請使用`v0.2.2`標籤；本次僅更新文件，不變更ZIP、標籤或發布內容。

<details>
<summary>v0.2.1 / historical guide</summary>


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

1. 從 [Windows 正式版 v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)下載 `inkling-rdna3-windows-gfx1100.zip`，在檔案總管中選取「全部解壓縮」，然後開啟解壓縮後的資料夾。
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

`build.ps1` 使用 AMD Clang 為 gfx1100 編譯 Release 版 `llama.dll` 與 `ggml-hip.dll`，並啟用 HIP Graph。`make_zip.py` 將兩個 DLL 與官方 b12606 伺服器（內建網頁介面）、測速程式、ROCm 10.0 的 BLAS 函式庫及核心程式一起打包，並取得上游授權條款。模型需另行準備。


</details>
