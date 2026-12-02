# Windows ROCmで使う Inkling 2 Mini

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

ソースビルドのDFlash 2対応候補では、DFlash 2のオン・オフを選択できます。DFlash 2を有効にすると、計算順序の違いにより、通常デコードと出力が一部異なる場合があります。完全に同じ出力が必要な場合はDFlash 2を無効にしてください。
無効化にはサーバーを終了し、`--spec-type none` を指定して `--spec-draft-*` の引数を外して再起動します。
[起動コマンドと無効化の手順](packaging/inkling-windows/README.ja.md#ソースビルドでdflash-2を試す) · [既知の問題](packaging/inkling-windows/RELEASE-NOTES.md)。この候補は既存の公開済みv0.2.1とは別で、分岐対処の実験パッチを含みません。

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

1. [正式版 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3) から `inkling-rdna3-windows-gfx1100.zip` をダウンロードし、「すべて展開」を選びます。公開ページにZIPのSHA-256もあります。ROCmランタイムは同梱されています。対応するAMDドライバーと [Visual C++ x64ランタイム](https://aka.ms/vs/17/release/vc_redist.x64.exe) が必要です。
2. [IQ4_NL](https://huggingface.co/ggml-org/Inkling-2-Mini-GGUF) または [Unsloth Mainline_Support UD-Q4_K_M](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main/Mainline_Support) のGGUFを別途用意します。Unsloth版は拡張子を `.gguf_file` から `.gguf` に変更します。
3. GGUFを **chat.cmd** にドラッグすると、ブラウザーにコンテキスト4,096トークンのローカルチャットが開きます。利用中はコンソールを開いたままにします。
4. 測速時はチャットのコンソールで **Ctrl+C** を押して停止し、同じGGUFを **bench.cmd** にドラッグします。GPU名と、ウォームアップ後に768トークンを生成した速度が表示されます。

## 本家llama.cppの資料

このフォークのベースはllama.cpp b12606です。本家のツール・開発手順、貢献案内、依存ライブラリの情報は以下から参照できます。[本家の文書一覧](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#documentation) · [本家への貢献](https://github.com/ggml-org/llama.cpp/blob/b12606/CONTRIBUTING.md) · [謝辞](https://github.com/ggml-org/llama.cpp/blob/b12606/README.md#acknowledgements) · [ライセンス](LICENSE)
