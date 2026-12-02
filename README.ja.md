# Windows ROCmで使う Inkling 2 Mini

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[Windows正式版 v0.2.3をダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)** · Windows x64 · Radeon RX 7900 XTX

ROCmランタイム同梱のZIPでInkling 2 Miniをローカル実行できます。既定は通常デコードで、DFlash 2は選択式です。

## v0.2.3の性能

![RX 7900 XTXとWindows 11でのv0.2.2比。DFlash 2の生成速度は5.67%、DFlash 2オフでの16,384トークン入力処理速度は10.71%向上。](benchmarks/inkling-rocm/v0.2.3/inkling-rdna3-v0.2.3-ja.png)

**DFlash 2の生成速度は167.99 → 177.54 tok/s**、DFlash 2オフでの**16,384トークンの入力処理は1,400.0 → 1,549.5 tok/s**でした。速度はサーバー起動単位で集計した中央値、向上率は同じブロックでの速度比の中央値です。

UD-Q4_K_Mでの対応測定では、DFlash 2によるPython・日本語の採点付き生成は両版とも288/288合格し、生成IDは全288組で一致しました。最適化経路では、条件によってv0.2.2と出力が一部異なる場合があります。[測定条件、出力サンプル、ダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)

## v0.2.2：DFlash 2（選択式）

![Inkling 2 Mini v0.2.2：合格した生成の速度中央値は通常50.97、DFlash 2 164.76 tok/s。RX 7900 XTX・Windows 11、両方式24/24合格。](benchmarks/inkling-rocm/v0.2.2/decode-ja.png)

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

## Windows ZIPで始める

1. [`inkling-rdna3-windows-gfx1100.zip`](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/inkling-rdna3-windows-gfx1100.zip)をダウンロードして「すべて展開」します。[ZIPのSHA-256](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/inkling-rdna3-windows-gfx1100.zip.sha256)
2. Inkling 2 MiniのテキストGGUFを別途用意します。モデルは同梱しません。[IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) · [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support)
3. GGUFを **`chat.cmd`** にドラッグするとローカルチャットが開きます。**既定は通常デコード**です。コンソールを開いたまま使い、終了時はCtrl+Cを押します。

ROCmランタイムは同梱済みです。対応AMDドライバーと[Visual C++ x64ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe)が必要です。Unslothの拡張子が`.gguf_file`の場合は`.gguf`に変更してください。

## ソースビルド

このリリースをソースからビルドする場合は、**タグ`v0.2.2`**を取得し、その[ビルド手順](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.2/packaging/inkling-windows/README.ja.md)に従ってください。今回のREADME更新は`main`へ実装変更を取り込むものではありません。[リリースノート](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2) · [梱包物のハッシュ比較・展開後の動作確認](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/release-validation.json)

<details>
<summary>過去の測定（v0.2.1・prefill・b12606比較）</summary>

**[v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1)** · Windows x64・Radeon RX 7900 XTX向け。長文入力用のWMMA Attentionを同梱し、初期設定はOFFです。

![Inkling 2 Mini v0.2.0 / v0.2.1 · RX 7900 XTX](benchmarks/inkling-rocm/charts/inkling-rdna3-v0.2.1-ja.png)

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


## 最適化の内容

入力を読み込むプリフィルでは、注意機構が必要とするメモリ配置に位置補正値を直接書き込み、中間コピーを省きます。回答を1トークンずつ生成するデコードでは、クリップや畳み込みなどのGPU処理をまとめ、複数の層で使う中間結果を再利用します。IQ4_NLでは、エキスパートのgate/up射影に4ウェーブのGPUカーネルも使用します。[最適化の詳細](benchmarks/inkling-rocm/README.md)

## 実測結果

### 入力の読み込み（プリフィル）

各GGUFで同一ビルドの高速化をオン・オフにして各5回測定しました。入力処理速度は16,384トークンで **IQ4_NLが36.9%、UD-Q4_K_Mが33.5%向上**し、4,096トークンではそれぞれ11.6%、10.7%向上しました。[生データ・正答検証・再現手順](benchmarks/inkling-rocm/prefill/README.md)

![16,384トークンの入力処理速度。IQ4_NLは884.48から1,210.57 tok/s、UD-Q4_K_Mは883.90から1,179.72 tok/sに向上。](benchmarks/inkling-rocm/charts/prefill.png)

### 回答の生成（デコード）

以下はIQ4_NLを使い、HIP Graphsを有効にして各5回測った平均（tok/s）です。pp512はプリフィル高速化を追加する前の測定値です。

![768トークンの生成速度。公式b12606は46.55 tok/s、8ウェーブ版は53.34 tok/s、4ウェーブ版は54.53 tok/s。](benchmarks/inkling-rocm/charts/decode.png)

| 測定項目 | 公式b12606 | 最適化・8ウェーブ | 最適化・4ウェーブ |
|---|---:|---:|---:|
| 512トークンの入力処理（pp512） | 1,557.49 | 1,557.21 | 1,556.51 |
| 128トークンの生成（tg128） | 46.00 | 52.94 | 54.16 |
| 768トークンの生成（tg768） | 46.55 | 53.34 | **54.53** |

両モードとも日本語25問に全問正答しました。25問の完答時間は8ウェーブで430.55秒、4ウェーブで365.76秒でした。4ウェーブでは生成トークン数も13.3%少なく、完答時間に影響しています。[ベンチマークの条件・標準偏差](benchmarks/inkling-rocm/llama-bench-b12606/README.md) · [問題・回答・採点方法](benchmarks/inkling-rocm/quality/README.md)

Unsloth Mainline_Support UD-Q4_K_Mのtg768は、ループ層のスケール修正（#32704）のみの48.63 tok/sから、最適化後は56.67 tok/sになりました（+16.54%）。このGGUFではgate/up重みの形式が異なり、IQ4_NL専用の4ウェーブカーネルの起動回数は0でした。比較した3構成はいずれも5問に全問正答しました。[UD-Q4_K_Mの測定と起動ログ](benchmarks/inkling-rocm/ud-q4km-pr32704/README.md)

## Windows ZIPの使い方

1. [正式版 v0.2.1](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.1) から `inkling-rdna3-windows-gfx1100.zip` をダウンロードし、「すべて展開」を選びます。公開ページにZIPのSHA-256もあります。ROCmランタイムは同梱されています。対応するAMDドライバーと [Visual C++ x64ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe) が必要です。
2. [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) または [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) のGGUFを別途用意します。Unsloth版は拡張子を `.gguf_file` から `.gguf` に変更します。
3. GGUFを **chat.cmd** にドラッグすると、ブラウザーにコンテキスト4,096トークンのローカルチャットが開きます。利用中はコンソールを開いたままにします。
4. 測速時はチャットのコンソールで **Ctrl+C** を押して停止し、同じGGUFを **bench.cmd** にドラッグします。GPU名と、ウォームアップ後に768トークンを生成した速度が表示されます。


</details>

## 本家llama.cppの資料

このフォークのベースはllama.cpp b12606です。本家のツール・開発手順、貢献案内、依存ライブラリの情報は以下から参照できます。[本家の文書一覧](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#documentation) · [本家への貢献](https://github.com/ggml-org/llama.cpp/blob/b12606/CONTRIBUTING.md) · [謝辞](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#acknowledgements) · [ライセンス](LICENSE)


