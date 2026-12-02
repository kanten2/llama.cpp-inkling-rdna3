# 在 Windows ROCm 上執行 Inkling 2 Mini

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[下載 Windows 版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)** · Windows x64 · Radeon RX 7900 XTX

## v0.2.3 效能

![在 RX 7900 XTX 和 Windows 11 上，相較於 v0.2.2，DFlash 2 解碼吞吐量提高 5.67%。關閉 DFlash 2 時，16,384 token 輸入的處理吞吐量提高 10.71%。](benchmarks/inkling-rocm/v0.2.3/inkling-rdna3-v0.2.3-en.png)

**DFlash 2 解碼速度從 167.99 提升到 177.54 tok/s**。關閉 DFlash 2 時，**16,384 token 輸入的處理速度從 1,400.0 提升到 1,549.5 tok/s**。速度為伺服器各次啟動的中位數，提升幅度為配對速度比的中位數。

使用 UD-Q4_K_M 進行配對測試，兩版在開啟 DFlash 2 後均通過全部 288 次 Python 和日語生成測試，288 組 token ID 全部一致。在其他條件下，最佳化後的路徑可能產生與 v0.2.2 不同的輸出。[測試條件、輸出範例與下載](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)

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
<summary>v0.2.1 历史记录 / 歷史紀錄</summary>


[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · 適用於 Windows x64 和 Radeon RX 7900 XTX。長文輸入的 WMMA Attention 預設關閉。

![Inkling 2 Mini v0.2.0 / v0.2.1 · RX 7900 XTX](benchmarks/inkling-rocm/charts/inkling-rdna3-v0.2.1-zh-Hant.png)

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


## 最佳化內容

預填充階段會依照注意力運算所需的記憶體排列方式，直接寫入相對位置偏差值，省去一次中間複製。逐一生成 token 時，程式會合併裁切與卷積等 GPU 運算，並重複使用多層共用的中間結果。IQ4_NL 的專家 gate/up 投影還會使用四個 wave 的 GPU 核心函式。[最佳化說明](benchmarks/inkling-rocm/README.md)

## 實測結果

### 提示詞處理（預填充）

針對每種 GGUF，在同一建置版本中分別開啟與關閉預填充融合，每種設定量測五次。輸入為 16,384 個 token 時，**IQ4_NL 吞吐量提升 36.9%，UD-Q4_K_M 提升 33.5%**。輸入為 4,096 個 token 時，分別提升 11.6% 與 10.7%。[原始數據、答案驗證與重現步驟](benchmarks/inkling-rocm/prefill/README.md)

![輸入吞吐量（tok/s）：IQ4_NL 884.48 → 1,210.57，UD-Q4_K_M 883.90 → 1,179.72。](benchmarks/inkling-rocm/charts/prefill.png)

### 回答生成（解碼）

下表為 IQ4_NL 啟用 HIP Graphs 後五次量測的平均值，單位為 tok/s。pp512 的數據取自加入預填充最佳化之前。

![生成速度（tok/s）：b12606 46.55，8 waves 53.34，4 waves 54.53。](benchmarks/inkling-rocm/charts/decode.png)

| 測試項目 | 官方 b12606 | 最佳化版（8 waves） | 最佳化版（4 waves） |
|---|---:|---:|---:|
| 處理 512 token (pp512) | 1,557.49 | 1,557.21 | 1,556.51 |
| 生成 128 token (tg128) | 46.00 | 52.94 | 54.16 |
| 生成 768 token (tg768) | 46.55 | 53.34 | **54.53** |

兩種模式均答對全部 25 道日文題。八個 wave 的模式共耗時 430.55 秒，四個 wave 的模式共耗時 365.76 秒。後者生成的 token 減少 13.3%，也縮短了作答時間。[測試條件與標準差](benchmarks/inkling-rocm/llama-bench-b12606/README.md) · [題目、回答與評分方式](benchmarks/inkling-rocm/quality/README.md)

使用 Unsloth Mainline_Support UD-Q4_K_M 時，tg768 從僅修正循環層縮放（#32704）的 48.63 tok/s 提升至最佳化後的 56.67 tok/s（+16.54%）。這款 GGUF 的 gate/up 權重格式不同，紀錄顯示 IQ4_NL 專用的四 wave 核心函式啟動次數為零。三種設定均答對全部五道題。[UD-Q4_K_M 測試與執行紀錄](benchmarks/inkling-rocm/ud-q4km-pr32704/README.md)

## 使用 Windows ZIP

1. 從 [v0.2.1 正式版頁面](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1) 下載 `inkling-rdna3-windows-gfx1100.zip`，在檔案總管選取「全部解壓縮」。發行頁面提供 ZIP 的 SHA-256 校驗值。壓縮檔已包含 ROCm 執行階段，系統需要相容的 AMD 驅動程式與 [Visual C++ x64 執行階段](https://aka.ms/vs/17/release/vc_redist.x64.exe)。
2. 另行下載 [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 或 [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) 的 GGUF。使用 Unsloth 版時，請將副檔名從 `.gguf_file` 改為 `.gguf`。
3. 將 GGUF 拖曳到 **chat.cmd**，瀏覽器會開啟上下文長度為 4,096 個 token 的本機文字聊天介面。聊天期間請保持主控台開啟。
4. 測速前在聊天主控台按 **Ctrl+C** 停止服務，再將同一 GGUF 拖曳到 **bench.cmd**。畫面會顯示顯示卡名稱，以及暖機後生成 768 個 token 的速度。

## 上游 llama.cpp 文件

本分支以 llama.cpp b12606 為基礎。上游專案提供工具文件、貢獻指南與第三方函式庫說明。[上游文件](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#documentation) · [貢獻指南](https://github.com/ggml-org/llama.cpp/blob/b12606/CONTRIBUTING.md) · [致謝](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#acknowledgements) · [授權條款](LICENSE)


</details>
