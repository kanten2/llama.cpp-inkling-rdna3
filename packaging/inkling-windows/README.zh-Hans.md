# 在 Windows 和 RX 7900 XTX 上运行 Inkling 2 Mini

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
<summary>v0.2.1 / historical guide</summary>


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

1. 从 [Windows 正式版 v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)下载 `inkling-rdna3-windows-gfx1100.zip`，在文件资源管理器中选择“全部解压缩”，然后打开解压后的文件夹。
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

`build.ps1` 使用 AMD Clang 为 gfx1100 编译 Release 版 `llama.dll` 和 `ggml-hip.dll`，并启用 HIP Graph。`make_zip.py` 将它们与官方 b12606 服务器（内置网页界面）、测速程序、ROCm 10.0 BLAS 库和内核打包，同时获取上游许可证文本。模型需单独准备。


</details>
