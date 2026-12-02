# Windows・RX 7900 XTX で使う Inkling 2 Mini

**[Download v0.2.3 / v0.2.3 ダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)** · Windows gfx1100

## v0.2.3：DFlash 2の検証とprefillのMoE投影を高速化

測定環境：**AMD Radeon RX 7900 XTX、Windows 11、通常クロック**。Inkling-2-Mini-UD-Q4_K_M、Q8_0のDFlash 2ドラフト（最大幅7）。Batch 1、greedy、F16 KV、Flash Attention有効、batch／ubatch 512、**出力上限512トークン**、プロンプトキャッシュなし。比較は、SHA-256を照合した公開済みv0.2.2 ZIPとv0.2.3を同じ回に実行順を入れ替えて測りました。

変更内容（rdna-nvfp4-gemv v1.12.0、`nvfp4_hip.dll` として同梱）：

- **Grouped Down**：DFlash 2の検証（幅2〜8）でのNVFP4 Expert Down投影。v0.2.2と計算結果がビット一致します。
- **Grouped Gate＋Up**：DFlash 2の検証（幅8）でのNVFP4 Expert Gate＋Up投影。Expertスケールと活性化（SiTU）を融合。
- **FP16 Routed Split-K**：512トークン単位のprefillでのNVFP4 Expert Gate＋UpとDown（FP16入力、FP32累積、4 wave）。

結果（速度は合格した生成のみで集計し、出力上限での打ち切りは別に数えます）：

| 測定 | 条件 | 合格率 | v0.2.2比 |
|---|---|---:|---:|
| DFlash 2のデコード | Python・日本語の採点12課題（実入力469〜506／4,059〜4,094トークン）、コンテキスト5,120、24回の対応起動 | 各288/288、打ち切り0 | **+5.67%**（中央値、95%信頼区間 +5.36〜+6.13%） |
| 通常デコード時のprefill | 検索課題、コンテキスト17,408、3対応ブロック | 全件合格 | **1,024入力 +14.46%、4,096 +12.24%、16,384 +10.71%** |
| DFlash 2有効時のprefill | 検索課題、コンテキスト5,120、6回の対応起動 | 各24/24、打ち切り0 | **1,024入力 +14.80%**（95%信頼区間 +14.16〜+15.29%）、**4,096 +12.93%**（+12.61〜+13.15%） |

DFlash 2のデコード速度（起動ごとの中央値）は、v0.2.2が164.6〜169.2 tok/s、v0.2.3が174.5〜178.8 tok/sでした。この課題での値であり、一般的な速度向上の保証ではありません。

**Grouped Gate＋UpまたはFP16 Routed Split-Kを有効にすると、v0.2.2と出力が一部異なる場合があります。** 8,192／16,384トークンの検索では、各長さ4件中3件で生成IDが一致し、残る1件もJSONの空白だけが異なり、答えは両方とも正解でした。コンテキスト5,120でのDFlash 2のprefill測定では24組中18組が一致し、残る6組（日本語1,024入力の課題）も同じくJSONの空白だけの違いでした。DFlash 2のデコード比較では、採点12課題の288組すべてで生成IDが一致しました。採点課題は両版とも全件合格です。

v0.2.2と同じ計算に戻すには、サーバーを停止し、同じPowerShellで次の3つの環境変数をすべて `0` にしてから再起動します。個別の経路を無効にする場合は、対応する環境変数だけを `0` にします。新しいPowerShellでは新しい経路が有効です。

```powershell
$env:INKLING_GROUPED_DOWN = '0'      # DFlash 2の検証、Down
$env:INKLING_GROUPED_GATE_UP = '0'   # DFlash 2の検証、Gate＋Up
$env:INKLING_PREFILL_SPLIT_K = '0'   # 512トークン単位のprefill、Gate＋UpとDown
```

`chat.cmd` の既定は通常デコードのままです。DFlash 2は引き続き選択式です。

### 既知の問題：24 GBでDFlash 2を大きいコンテキストで使う場合

DFlash 2を有効にし、ドラフトのbatchが既定のまま `-c` を大きくすると、VRAMが不足することがあります。このときWindowsがエラーを出さずにメモリの一部をシステムメモリへ移し、prefillが約7倍遅くなります。測定したPC（他のアプリが約2.3 GBのVRAMを使用）では、`-c 13312` は正常、`-c 14336` 以上で遅くなりました。境目はGPUを使う他のアプリによって変わります。v0.2.2でも同じです。通常デコードは `-c 17408` まで影響を受けませんでした。

| v0.2.2、DFlash 2、4,096入力のprefill | `-c` 5,120〜13,312 | `-c` 14,336〜17,408 |
|---|---:|---:|
| prefill時間 | 2.74〜2.79秒 | 18.9〜19.3秒 |
| システムメモリへ移ったサーバーのメモリ | 約0.2 GB | 1.8〜2.1 GB |

回避方法：`--spec-draft-n-ubatch 64` を追加します。ドラフトの計算バッファが813 MiBから102 MiBに減ります。`-c 17408` では、付けない場合に比べてprefillが6.58倍、デコードが1.15倍速くなり（対応比）、16/16件で同じ生成IDを出力しました。v0.2.2・v0.2.3とも、採点12課題と8,192／16,384トークンの検索8件に合格しています。`-c 5120` ではDFlash 2のprefillが約1〜1.5%遅くなります。原因はエンジンのメモリ見積もりがドラフトを数えないことで、v0.2.3では修正していません。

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

1. [Windows 正式版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)の `inkling-rdna3-windows-gfx1100.zip` をダウンロードし、エクスプローラーで「すべて展開」を選びます。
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

`build.ps1` はこのチェックアウトから `llama.dll`、`ggml-hip.dll`、`llama-server-impl.dll`、MITライセンスの `nvfp4_hip.dll` をAMD Clangでgfx1100向けにビルドします。`make_zip.py` は公式b12606のサーバー起動用実行ファイル、ベンチマーク、ROCm 10.0のBLASライブラリとカーネルを組み合わせます。公開ZIPには品質ゲートで検証したランタイムを収録しています。ローカルで作成したDLLやZIPのハッシュには差が出る場合があります。モデルは別途用意してください。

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

24 GBのGPUでDFlash 2を使い、コンテキストを約13,000トークンより大きくする場合は、`--spec-draft-n-ubatch 64` を追加してください。付けないと、エラーを出さずにVRAMが不足し、prefillが約7倍遅くなることがあります（リリースノートを参照）。付けると、`-c 5120` でのDFlash 2のprefillが約1〜1.5%遅くなります。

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
