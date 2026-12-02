# 在 Windows ROCm 上运行 Inkling 2 Mini

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[下载 Windows 版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)** · Windows x64 · Radeon RX 7900 XTX

## v0.2.3 性能

![在 RX 7900 XTX 和 Windows 11 上，相比 v0.2.2，DFlash 2 解码吞吐量提高 5.67%。关闭 DFlash 2 时，16,384 token 输入的处理吞吐量提高 10.71%。](benchmarks/inkling-rocm/v0.2.3/inkling-rdna3-v0.2.3-en.png)

**DFlash 2 解码速度从 167.99 提升到 177.54 tok/s**。关闭 DFlash 2 时，**16,384 token 输入的处理速度从 1,400.0 提升到 1,549.5 tok/s**。速度为服务器各次启动的中位数，提升幅度为配对速度比的中位数。

使用 UD-Q4_K_M 进行配对测试，两版在开启 DFlash 2 后均通过全部 288 次 Python 和日语生成测试，288 组 token ID 全部一致。在其他条件下，优化后的路径可能产生与 v0.2.2 不同的输出。[测试条件、输出示例与下载](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)

## v0.2.2：DFlash 2（可选）

[下载Windows ZIP](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)。默认仍为普通解码；无需源码构建。解压后停止已运行的服务器，从ZIP目录运行下面的PowerShell命令（替换模型路径）。关闭DFlash 2时，停止服务器，改用`--spec-type none`并移除所有`--spec-draft-*`参数后重启。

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

### 下载草稿模型

从[maternion/Inkling-2-Mini-DFlash2-GGUF](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF)下载[Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf（约538 MB）](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/resolve/99bde2f1a9da85b636037de946040c4c98623f08/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf?download=true)。链接固定到实测所用版本`99bde2f1a9da85b636037de946040c4c98623f08`。单独保存文件，并把路径传给`--spec-draft-model`。

SHA-256：`fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168`。可运行`Get-FileHash -Algorithm SHA256 "C:\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"`核对。

这是第三方量化并发布的模型，不是本分支自行制作或重新分发的模型。发布者的[模型卡](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF#license)标注**Apache-2.0**；请遵守原发布者的许可及署名要求。目标模型也需另行下载，Windows ZIP不包含模型。

### 启动命令中的环境变量

| 变量 | 用途及是否必需 |
| --- | --- |
| `INKLING_PP_FUSE=1` | 启用Inkling预填充位置偏置／掩码融合；启动时可选，为复现实测配置设为1。 |
| `GGML_HIP_IQ4_GATE4=1` | 选择IQ4_NL gate/up的4-wave路径；可选，**对本次UD-Q4_K_M测量不生效**，保留它仅为记录原测量环境。 |
| `GGML_HIP_DISABLE_SCALE_ADD_FUSION=1` | 禁用SCALE＋ADD融合，分别执行；并非启动DFlash 2所必需，但复现实测运算配置时应保持为1。 |

四份普通／DFlash 2评分运行日志中，`IQ4_NL gate/up: using 4 waves`启用标记均为0次，四份日志均有预填充融合标记。代码也将gate4限定于`GGML_TYPE_IQ4_NL`，它不是本次UD-Q4_K_M加速的来源。[适用条件](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.2/ggml/src/ggml-cuda/mmvq.cu#L1366-L1382)

### PowerShell环境继承与连接地址

`$env:`设置适用于当前PowerShell及其子进程。在同一窗口启动`chat.cmd`会继承环境，但启动器会把gate4及disable-scale-add重新设为1，仅在`INKLING_PP_FUSE`未设置时才设为1。因此已有的`INKLING_PP_FUSE=0`会被保留。从开始菜单独立打开一个新的PowerShell可回到启动器的标准配置；在已修改的窗口中运行`pwsh`仍会继承环境。这些命令不把变量永久写入用户或系统配置。

服务器显示开始监听后，在浏览器打开**[http://127.0.0.1:8080](http://127.0.0.1:8080)**。此地址只供本机访问；若更改`--port`，URL也需使用相同端口。`chat.cmd`会自动打开浏览器。

### 加速效果取决于内容

DFlash 2的效果取决于目标模型接受草稿token的比例。**会话文本的提升可能小于代码。** 已公布的代码／结构化日语任务并不代表会话性能，不能保证每个提示都有约3.2倍的速度。

### 测量条件与注意事项

RX 7900 XTX、Windows 11、普通时钟；Inkling-2-Mini-UD-Q4_K_M和Q8_0草稿（最大宽度7）。Python／日语12项评分任务×每模式2次，均通过24/24。合格输出的速度中位数：**50.97 → 164.76 tok/s**。输入约500／4,100 token（实际469–506／4,059–4,094），输出上限512，实际58–294，自然结束。Batch 1、greedy、上下文5120、F16 KV、Flash Attention开启。模板中设置数值`reasoning_effort=0`并显式加上回答头`<|message_model|><|content_text|>`。错误或截断回答不计入速度，但保留在合格率分母中；两轮交替执行。

**DFlash 2开启后，输出可能与普通解码不同。** 本次24组token ID完全一致，但长输入已有分歧记录；如要求相同输出请关闭。此速度不含输入处理，不能保证推理开启或长输出的加速，也不能与旧tg768的56.67 tok/s直接比较。[原始数据](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/scored-benchmark.json)

源码构建请使用`v0.2.2`标签；本次仅更新文档，不更改ZIP、标签或发布内容。

<details>
<summary>v0.2.1 历史记录 / 歷史紀錄</summary>


[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · 适用于 Windows x64 和 Radeon RX 7900 XTX。长文本输入的 WMMA Attention 默认关闭。

![Inkling 2 Mini v0.2.0 / v0.2.1 · RX 7900 XTX](benchmarks/inkling-rocm/charts/inkling-rdna3-v0.2.1-zh-Hans.png)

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


## 优化内容

预填充阶段直接按注意力计算所需的内存布局写入相对位置偏置，省去一次中间复制。逐个生成 token 时，程序合并裁剪和卷积等 GPU 操作，并复用多层共用的中间结果。IQ4_NL 的专家 gate/up 投影还会使用四 wave 的 GPU 内核。[优化说明](benchmarks/inkling-rocm/README.md)

## 实测结果

### 提示词处理（预填充）

对每种 GGUF，在同一构建版本中分别开启和关闭预填充融合，每种配置测量五次。输入为 16,384 个 token 时，**IQ4_NL 吞吐量提高 36.9%，UD-Q4_K_M 提高 33.5%**。输入为 4,096 个 token 时，分别提高 11.6% 和 10.7%。[原始数据、答案核验与复现步骤](benchmarks/inkling-rocm/prefill/README.md)

![输入吞吐量（tok/s）：IQ4_NL 884.48 → 1,210.57，UD-Q4_K_M 883.90 → 1,179.72。](benchmarks/inkling-rocm/charts/prefill.png)

### 回答生成（解码）

下表为 IQ4_NL 开启 HIP Graphs 后五次测量的平均值，单位为 tok/s。pp512 的数据采集于加入预填充优化之前。

![生成速度（tok/s）：b12606 46.55，8 waves 53.34，4 waves 54.53。](benchmarks/inkling-rocm/charts/decode.png)

| 测试项 | 官方 b12606 | 优化版（8 waves） | 优化版（4 waves） |
|---|---:|---:|---:|
| 处理 512 token (pp512) | 1,557.49 | 1,557.21 | 1,556.51 |
| 生成 128 token (tg128) | 46.00 | 52.94 | 54.16 |
| 生成 768 token (tg768) | 46.55 | 53.34 | **54.53** |

两种模式均答对全部 25 道日语题。八 wave 模式总耗时 430.55 秒，四 wave 模式总耗时 365.76 秒。四 wave 模式生成的 token 减少了 13.3%，这也缩短了完成时间。[测试条件与标准差](benchmarks/inkling-rocm/llama-bench-b12606/README.md) · [题目、回答与评分方法](benchmarks/inkling-rocm/quality/README.md)

对于 Unsloth Mainline_Support UD-Q4_K_M，tg768 从仅修复循环层缩放（#32704）时的 48.63 tok/s 提高到优化后的 56.67 tok/s（+16.54%）。这款 GGUF 的 gate/up 权重格式不同，日志中 IQ4_NL 专用的四 wave 内核调用次数为零。三种配置均答对全部五道题。[UD-Q4_K_M 测试与运行日志](benchmarks/inkling-rocm/ud-q4km-pr32704/README.md)

## 使用 Windows ZIP

1. 从 [v0.2.1 正式版页面](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1) 下载 `inkling-rdna3-windows-gfx1100.zip`，在资源管理器中选择“全部解压缩”。发布页面提供 ZIP 的 SHA-256 校验值。压缩包已包含 ROCm 运行时，系统需要兼容的 AMD 驱动和 [Visual C++ x64 运行时](https://aka.ms/vs/17/release/vc_redist.x64.exe)。
2. 另行下载 [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) 或 [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) 的 GGUF。使用 Unsloth 版时，将扩展名从 `.gguf_file` 改为 `.gguf`。
3. 将 GGUF 拖到 **chat.cmd**，浏览器会打开上下文长度为 4,096 个 token 的本地文本聊天界面。聊天期间保持控制台开启。
4. 测速前在聊天控制台按 **Ctrl+C** 停止服务，再将同一 GGUF 拖到 **bench.cmd**。屏幕会显示显卡名称和预热后生成 768 个 token 的速度。

## 上游 llama.cpp 文档

本分支基于 llama.cpp b12606。上游项目提供工具文档、贡献指南和第三方库说明。[上游文档](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#documentation) · [贡献指南](https://github.com/ggml-org/llama.cpp/blob/b12606/CONTRIBUTING.md) · [致谢](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#acknowledgements) · [许可证](LICENSE)


</details>
