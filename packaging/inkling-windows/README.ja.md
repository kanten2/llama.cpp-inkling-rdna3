# Windows・RX 7900 XTX で使う Inkling 2 Mini

## v0.2.2：DFlash 2（選択式）

採点課題でのデコード速度が、DFlash 2により**約3.2倍**になりました（合格した生成の中央値：**50.97 → 164.76 tok/s**。両方式の中央値の比）。既定は通常デコードのままです。

- **有効にする方法：公開済みWindows ZIPで利用できます。ソースビルドは不要です。** ZIPをすべて展開し、起動中のサーバーを停止して、下のPowerShellコマンドを実行します。対象GGUFと対応するInkling 2 Mini用DFlash 2ドラフトQ8_0は別途必要です。`chat.cmd`へのドラッグだけではDFlash 2は有効になりません。
- **無効に戻す方法：** サーバーを停止し、`--spec-type none`を指定して`--spec-draft-*`を外して再起動します。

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

### ドラフトモデルの入手先

[maternion/Inkling-2-Mini-DFlash2-GGUF](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF)の[Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf（約538 MB）](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/resolve/99bde2f1a9da85b636037de946040c4c98623f08/Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf?download=true)をダウンロードしてください。測定に使ったリビジョン`99bde2f1a9da85b636037de946040c4c98623f08`に固定したリンクです。別途保存し、そのパスを`--spec-draft-model`に指定します。

SHA-256：`fb1401ea63549d7f669d2b7a676ef364b09b6866464478d9303e333631a7b168`。`Get-FileHash -Algorithm SHA256 "C:\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf"`で確認できます。

このドラフトは第三者が量子化・公開したもので、本フォークの自作モデルでも再配布物でもありません。公開元の[モデルカード](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF#license)は**Apache-2.0**を明記しています。公開元のライセンス・帰属表示条件に従ってください。対象モデルも別途必要で、Windows ZIPにモデルは含まれません。

### 起動コマンドの環境変数

| 変数 | 目的・必須か任意か |
| --- | --- |
| `INKLING_PP_FUSE=1` | Inklingのprefill位置バイアス／マスク融合を有効化。起動には任意ですが、測定構成を再現するため1を指定します。 |
| `GGML_HIP_IQ4_GATE4=1` | IQ4_NLのgate/upを4ウェーブで処理する任意設定。**今回のUD-Q4_K_M測定では無効**で、測定時の環境を示すため残しています。 |
| `GGML_HIP_DISABLE_SCALE_ADD_FUSION=1` | SCALE＋ADD融合を無効にして別演算で処理。DFlash 2の起動自体には必須ではありませんが、公開測定の演算構成を再現するため1を維持します。 |

採点測定の通常／DFlash 2の計4本のログで、`IQ4_NL gate/up: using 4 waves`の使用マーカーは0件、prefill融合の使用マーカーは4本とも確認しました。実装も`GGML_TYPE_IQ4_NL`に限定されており、UD-Q4_K_Mで今回の速度を生んだ設定ではありません。[gate4の適用条件](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.2/ggml/src/ggml-cuda/mmvq.cu#L1366-L1382)

### PowerShellの設定持ち越しと接続先

`$env:`の設定は現在のPowerShellと子プロセスに引き継がれます。同じウィンドウで`chat.cmd`を起動すると引き継ぎますが、ランチャーはgate4とdisable-scale-addを1に再設定し、`INKLING_PP_FUSE`は未設定時だけ1にします。たとえば既存の`INKLING_PP_FUSE=0`は持ち越されます。スタートメニューから独立した新しいPowerShellを開けば、ランチャーの標準設定に戻ります。変更済みのPowerShell内で単に`pwsh`を起動すると設定を継承するため、別扱いです。このコマンドはユーザー／システム環境変数へ永続保存しません。

サーバーの待ち受け開始が表示されたら、ブラウザーで**[http://127.0.0.1:8080](http://127.0.0.1:8080)**を開いてください。接続はこのPC内だけです。`--port`を変更した場合はURLも同じポートに変更します。`chat.cmd`の場合はブラウザーが自動で開きます。

### 内容による速度差

DFlash 2の効果は、対象モデルがドラフトの提案トークンをどれだけ採択するかによって変わります。**会話文ではコードより効果が小さくなる場合があります。** 公開値はコード・構造化した日本語課題での測定で、会話文を含むすべての入力で約3.2倍になることは保証していません。



### 測定条件

- GPU・OS：AMD Radeon RX 7900 XTX、Windows 11、通常クロック。
- モデル：Inkling-2-Mini-UD-Q4_K_M、DFlash 2ドラフトQ8_0（最大幅7）。
- 課題：Python・日本語の採点課題12件×各方式2回。合格率は両方式とも**24/24**。
- 入力：約500／約4,100トークン（実入力469～506／4,059～4,094）。**出力上限512トークン**、生成長58～294トークン、自然終了。
- 設定：Batch 1、greedy、コンテキスト5,120、F16 KV、Flash Attention有効、prefill batch／ubatch 512。
- 回答形式：GGUFのチャットテンプレートに数値の`reasoning_effort=0`を渡し、回答用ヘッダー`<|message_model|><|content_text|>`を明示した、思考文を生成しない入力形式。`reasoning_effort=0`だけで推論オフを保証するという意味ではありません。
- 集計：誤答・打ち切りは速度集計から除き、合格率の分母には含めます。実行順を交互にした2ブロックで測定しました。

上のコマンドはサーバーの起動例です。出力上限やgreedy、回答形式は測定リクエスト側で指定しました。Python関数は各6テスト、日本語は正解JSONで採点しています。[入力・出力・計時の生データ](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/scored-benchmark.json)

この数値は上記の課題でのデコード速度です。入力の読み込み時間や、推論オン・長い出力での速度向上を保証するものではありません。過去のtg768（56.67 tok/s）とは条件が異なるため、直接比較できません。出力上限1,024は別の打ち切り原因調査で使った値で、この速度測定には使っていません。

### 注意

DFlash 2を有効にすると、計算順序の違いにより、通常デコードと出力が一部異なる場合があります。今回の24組では生成IDが全一致しましたが、長い入力では差を確認しています。通常デコードと完全に同じ出力が必要な場合は無効にしてください。

[v0.2.2 Download](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)。 ソースビルドにはタグ`v0.2.2`を使用してください。

<details>
<summary>v0.2.1 / historical guide</summary>


[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · Windows x64・Radeon RX 7900 XTX向け。長文入力用のWMMA Attentionを同梱し、初期設定はOFFです。

IQ4_NLで16,384トークンを入力し、1,000トークンを生成しました。全設定で同じ2入力を各1回測定したウォーム時の平均です。

| 設定 | 入力 (tok/s) | 生成 (tok/s) | リクエスト全体 (秒) |
|---|---:|---:|---:|
| v0.2.0 | 1,334.74 | 50.27 | 32.17 |
| v0.2.1 (標準) | 1,405.37 | 50.11 | 31.61 |
| v0.2.1 (WMMA) | 1,536.54 | 50.20 | 30.59 |

RX 7900 XTX・Windows ROCmで、WMMAを既定OFFのまま、v0.2.0比で16K入力速度が **5.29%向上**しました。平均リクエスト時間は **1.76%短縮**しました。検証した2入力では、標準設定で生成した各1,000トークンがv0.2.0とすべて一致しました。WMMAを有効にすると生成内容が変わる場合があります。 [16K benchmark](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.1/benchmarks/inkling-rocm/v0.2.1/speed.json)

WMMAを有効にするには、ZIPを展開したフォルダーでPowerShellを開き、次を実行します。新しいPowerShellでは標準設定で起動します。

```powershell
$env:INKLING_ATTN_DIRECT = '1'
$env:INKLING_ATTN_WMMA = '1'
.\chat.cmd "C:\models\Inkling-2-Mini-IQ4_NL.gguf"
```


## ZIPでチャットと速度測定を始める

1. [Windows 正式版 v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)の `inkling-rdna3-windows-gfx1100.zip` をダウンロードし、エクスプローラーで「すべて展開」を選びます。
2. [ggml-org IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) または [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) のテキストモデルを用意します。Unsloth版は `Mainline_Support` 内のファイルを選び、拡張子を `.gguf_file` から `.gguf` に変更してください。モデルは元のフォルダに置いたまま使えます。
3. GGUFを **chat.cmd** にドラッグすると、読み込み後に既定のブラウザーでローカルチャットが開きます。コンテキスト長は4,096トークンです。使用中はコンソールを開いたままにし、終了するときはそこで Ctrl+C を押します。
4. 速度を測るときはチャットなどGPUを使う推論を終了し、同じGGUFを **bench.cmd** にドラッグします。GPU名と **tg768の生成速度（tok/s）** が表示されます。ウォームアップ後、コンテキスト深度0から768トークンを1回計測します。モデルの読み込み時間は計測外です。自動実行では `INKLING_NO_PAUSE=1` でキー入力待ちを省けます。

Windows x64、対応するAMDドライバー、[Visual C++ x64 ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe)が必要です。ROCmランタイムとgfx1100用カーネルはZIPに同梱しています。ZIPのSHA-256はリリースページに、各ファイルの値は `SHA256SUMS.txt` にあります。

## 表示言語を選ぶ

起動メッセージにはWindowsの表示言語を使います。切り替えるには、展開先のPowerShellで次のように実行します。モデルのパスは手元のものに置き換えてください。`en`、`ja`、`zh-Hans`、`zh-Hant` を指定でき、それ以外の言語は英語表示になります。設定はそのターミナルだけに適用されます。同梱のllama.cppのWeb画面とエンジンの診断ログは上流版の表記です。質問は希望する言語で入力できます。

```powershell
$env:INKLING_LANG = 'ja'
.\chat.cmd ".\model.gguf"
```

## 計測結果

配布ZIPではプロンプトの読み込み（プリフィル）の高速化が標準で有効です。16,384トークンを各5回測ると、IQ4_NLはオフ18.54秒・オン13.53秒、UD-Q4_K_Mはオフ18.54秒・オン13.89秒でした。通常のチャットは4,096トークンのコンテキストで起動します。比較する場合はPowerShellで `$env:INKLING_PP_FUSE = '0'` を設定してからCMDを起動し、有効に戻すには `'1'` を指定してください。 [プリフィルの測定結果と16Kでの再現手順](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm/prefill)

RX 7900 XTXでのtg768（各5回の平均）は、IQ4_NLが公式b12606の **46.55 → 最適化版54.53 tok/s**、Mainline_Support UD-Q4_K_Mがループスケール修正のみの **48.63 → 最適化版56.67 tok/s** でした。IQ4_NLの最適化2設定はいずれも日本語25問に全問正解しました。[速度測定と正答検証](https://github.com/kanten2/llama.cpp-inkling-rdna3/tree/v0.1.0/benchmarks/inkling-rocm)

## ソースからビルドする

VS 2022のDeveloper PowerShellを開き、x64 C++ツールセット、Windows SDK、CMake、Ninja、Git、64ビット版Python 3を用意します。このリリースタグのソースのルートで以下を実行します。[AMD ROCm 10.0の導入手順](https://rocm.docs.amd.com/en/docs-10.0.0/install/rocm.html)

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

`build.ps1` はAMD Clangで `llama.dll` と `ggml-hip.dll` をReleaseビルドします。対象はgfx1100、HIP Graphは有効です。`make_zip.py` は公式b12606のWeb UI内蔵サーバー、ベンチマーク、ROCm 10.0のBLASライブラリとカーネルをまとめ、ライセンス文書を取得します。生成したZIPにモデルは含まれません。


</details>
