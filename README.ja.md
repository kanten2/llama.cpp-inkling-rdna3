# Windows ROCmで使う Inkling 2 Mini

[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md)

**[Windows正式版 v0.2.2をダウンロード](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.2)** · Windows x64 · Radeon RX 7900 XTX

ROCmランタイム同梱のZIPでInkling 2 Miniをローカル実行できます。既定は通常デコードです。v0.2.2では、検証済みのWindows構成でDFlash 2を選択できます。

![Inkling 2 Mini v0.2.2：合格した生成の速度中央値は通常50.97、DFlash 2 164.76 tok/s。RX 7900 XTX・Windows 11、両方式24/24合格。](benchmarks/inkling-rocm/v0.2.2/decode-ja.png)

## v0.2.2の採点付き生成確認

**合格した生成の速度中央値：通常デコード 50.97 tok/s → DFlash 2 164.76 tok/s**。以下の課題と条件での結果であり、すべての生成で同じ速度を保証するものではありません。

| 条件 | 測定内容 |
| --- | --- |
| GPU・OS | Radeon RX 7900 XTX・Windows 11、通常クロック |
| モデル・ドラフト | Inkling-2-Mini-UD-Q4_K_M・DFlash2-Draft-Q8_0 |
| 課題 | Python・日本語の採点課題 **12件×2回（各方式）** |
| 入力 | 512／4,096トークン予算。実入力469～506／4,059～4,094 |
| 生成 | Batch 1・greedy・**出力上限512トークン**・自然終了。生成長58～294 |
| 合格率 | 通常 **24/24**・DFlash 2 **24/24** |
| 生成ID | 今回の対応する **24組すべて一致** |

Python関数は各6テスト、日本語は正解JSONで採点しました。誤答や上限で打ち切られた回答は速度集計から除外し、合格率の分母には残します。速度は生成区間のみで、prefill・モデル読み込み時間を含みません。実行順を交互にした2ブロックの測定です。[詳しい条件・グラフ用データ](benchmarks/inkling-rocm/v0.2.2/README.md) · [入力・出力・計時の生データ](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/scored-benchmark.json)

> **既知の問題：DFlash 2を有効にすると、通常デコードと出力が一部異なる場合があります。** 長い入力では分岐を確認済みです。今回の24組の一致は、すべての入力での一致を保証しません。通常デコードと同じ出力が必要な場合はDFlash 2を無効にしてください。

以前の約174 tok/s等は「繰り返し出力での測定値／未採点の診断値」として保存し、**リリースの性能根拠には使いません**。下部に残す過去のprefill・カーネル測定は別条件です。

## Windows ZIPで始める

1. [`inkling-rdna3-windows-gfx1100.zip`](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/inkling-rdna3-windows-gfx1100.zip)をダウンロードして「すべて展開」します。[ZIPのSHA-256](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/inkling-rdna3-windows-gfx1100.zip.sha256)
2. Inkling 2 MiniのテキストGGUFを別途用意します。モデルは同梱しません。[IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) · [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support)
3. GGUFを **`chat.cmd`** にドラッグするとローカルチャットが開きます。**既定は通常デコード**です。コンソールを開いたまま使い、終了時はCtrl+Cを押します。

ROCmランタイムは同梱済みです。対応AMDドライバーと[Visual C++ x64ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe)が必要です。Unslothの拡張子が`.gguf_file`の場合は`.gguf`に変更してください。

## DFlash 2のオン・オフ

DFlash 2には対象モデルに加え、対応するInkling 2 Mini用Q8_0ドラフトGGUFが必要です。[v0.2.2の日本語ガイド](https://github.com/kanten2/llama.cpp-inkling-rdna3/blob/v0.2.2/packaging/inkling-windows/README.ja.md)の完全な起動コマンドで、展開したパッケージのサーバーを起動します。`chat.cmd`へのドラッグだけでは有効になりません。

無効にするにはサーバーを停止し、**`--spec-type none`**を指定して、**`--spec-draft-*`の引数をすべて外して**再起動してください。長文入力用WMMA Attentionも既定OFFのままです。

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
