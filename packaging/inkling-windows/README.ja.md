# Windows・RX 7900 XTX で使う Inkling 2 Mini

**[Download v0.2.2 / v0.2.2 ダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)** · Windows gfx1100

## v0.2.2：選択式DFlash 2と採点付き生成の確認

測定環境：**AMD Radeon RX 7900 XTX、Windows 11**。Inkling-2-Mini-UD-Q4_K_M、Q8_0のDFlash 2ドラフトを使用。課題は**Python・日本語の採点課題12件×2回（各方式）**。入力予算512／4,096トークン（実入力469～506／4,059～4,094）、Batch 1、greedy、**出力上限512トークン**、EOSで自然終了。コンテキスト5120、prefill batch／ubatch 512、F16 KV、Flash Attention有効、通常クロック、ドラフト最大幅7。合格率は両方式とも **24/24**。

**合格した生成の速度中央値：通常デコード 50.97 tok/s → DFlash 2 164.76 tok/s**。

この課題でのデコード速度であり、prefill・読み込み時間や一般的な速度向上の保証ではありません。生成長は58～294トークン。背景段落・最終指示を途中で切らず、GGUFのチャットテンプレートに数値のreasoning_effort=0と回答用ヘッダーを明示しました。誤答・出力上限での打ち切りは速度集計から除外し、合格率の分母には残します。実行順を交互にした2ブロックで測定しました。

今回の24組は生成IDが全一致しましたが、長い入力では分岐を確認済みです。**DFlash 2を有効にすると、通常デコードと出力が一部異なる場合があります。** 完全に同じ出力が必要な場合は、サーバーを停止し、`--spec-type none`を指定して`--spec-draft-*`を外して再起動してください。`chat.cmd`の既定は通常デコードのままです。

以前の約174 tok/s等は「繰り返し出力での測定値／未採点の診断値」として保存し、このリリースの速度の根拠には使いません。以下に残るv0.2.1の測定値は別条件の過去記録です。分岐対処・残差混合の実験パッチは含めません。

> **性能根拠の撤回（2026/12/01）：** 生の日本語／Python 512・4,096入力で測った過去のDFlash 2速度（約174 tok/s等）は、反復出力または未採点出力での診断記録です。有用な回答の速度を示す根拠やリリース用の比較図には使用しません。正解判定後に速度を集計するベンチマークへ置き換えます。保存入力によるカーネル単体の測定とは区別します。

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

1. [Windows 正式版 v0.2.2](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)の `inkling-rdna3-windows-gfx1100.zip` をダウンロードし、エクスプローラーで「すべて展開」を選びます。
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

## ソースビルドでDFlash 2を試す

このソースから作成したWindowsパッケージでは、Inkling 2 MiniのDFlash 2をサーバーの引数で有効にできます。展開したパッケージのルートでPowerShellを開き、対象GGUFとInkling 2 Mini用のドラフトGGUFを指定します。下記の例はRX 7900 XTX、UD-Q4_K_M、Q8_0ドラフトで検証した構成です。
パッケージの `runtime/bin` と `runtime/.kpack` は、展開時の位置関係で使用します。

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

DFlash 2を有効にすると、計算順序の違いにより、通常デコードと出力が一部異なる場合があります。
完全に同じ出力が必要な場合はDFlash 2を無効にしてください。
これはDFlash 2オン・オフ間の比較についての注意であり、異なるGPU・ビルド間の出力一致を保証するものではありません。

DFlash 2は選択式です。上記のサーバーを終了し、`--spec-type none` を指定して再起動すると無効になります。
`--spec-draft-*` の引数も外します。同じパッケージの `runtime/bin` で実行する例です。

```powershell
.\llama-server.exe -m "C:\models\Inkling-2-Mini-UD-Q4_K_M.gguf" `
    --spec-type none --device ROCm0 -ngl 99 -c 5120 -b 512 -ub 512 -np 1 `
    -ctk f16 -ctv f16 -fa on --no-warmup --host 127.0.0.1 --offline
```

`chat.cmd` の既定起動はDFlash 2を使用しません。既知の問題は同梱の [リリースノート](RELEASE-NOTES.md) を参照してください。
