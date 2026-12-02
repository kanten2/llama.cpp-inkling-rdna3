# Inkling RDNA3 v0.2.3 — Windows gfx1100

## v0.2.3: faster MoE projections for DFlash 2 verification and prefill

Tested on **AMD Radeon RX 7900 XTX, Windows 11, normal clocks**, with Inkling-2-Mini-UD-Q4_K_M and the Q8_0 DFlash 2 draft (draft maximum 7). Batch 1, greedy decoding, F16 KV, Flash Attention on, batch/ubatch 512, **512-token output limit**, prompt cache off. Every comparison ran the published v0.2.2 ZIP (SHA-256 checked) and v0.2.3 in the same session, alternating their order.

What changed (from rdna-nvfp4-gemv v1.12.0, bundled as `nvfp4_hip.dll`):

- **Grouped Down**: NVFP4 expert Down projection for DFlash 2 verification widths 2–8. Bit-identical to the v0.2.2 path.
- **Grouped Gate+Up**: NVFP4 expert Gate+Up projection for DFlash 2 verification width 8, with the expert scale and SiTU fused.
- **FP16 Routed Split-K**: NVFP4 expert Gate+Up and Down for 512-token prefill ubatches (FP16 inputs, FP32 accumulation, 4 waves).

Results (only passing generations are timed; length-limited outputs are counted separately):

| Measurement | Condition | Pass rate | v0.2.3 vs v0.2.2 |
|---|---|---:|---:|
| DFlash 2 decode | 12 scored Python/Japanese tasks (inputs 469–506 / 4,059–4,094 tokens), context 5,120, 24 paired server launches | 288/288 each, 0 truncated | **+5.67%** median (95% CI +5.36 to +6.13%) |
| Normal-decode prefill | retrieval prompts, context 17,408, 3 paired blocks | all passed | **1,024 tokens +14.46%, 4,096 +12.24%, 16,384 +10.71%** |
| DFlash 2 prefill | retrieval prompts, context 5,120, 6 paired server launches | 24/24 each, 0 truncated | **1,024 tokens +14.80%** (95% CI +14.16 to +15.29%), **4,096 +12.93%** (+12.61 to +13.15%) |

DFlash 2 decode medians per launch were 164.6–169.2 tok/s for v0.2.2 and 174.5–178.8 tok/s for v0.2.3 on these tasks. These are throughput figures for these scored tasks, not a general speed guarantee.

**With Grouped Gate+Up or FP16 Routed Split-K enabled, output can differ in part from v0.2.2.** In the 8,192/16,384-token retrieval checks, 3 of 4 outputs per length had identical token IDs; the remaining one differed only in JSON whitespace and both answers were correct. In the DFlash 2 prefill check at context 5,120, 18 of 24 paired outputs were identical; the other 6 (one Japanese 1,024-token prompt) differed in the same way. In the DFlash 2 decode comparison, all 288 paired outputs of the 12 scored tasks had identical token IDs. All scored tasks passed in both versions.

To return to the v0.2.2 computation, stop the server, set all three switches to `0` in the same PowerShell, and start it again. A fresh shell uses the new paths.

```powershell
$env:INKLING_GROUPED_DOWN = '0'      # DFlash 2 verification, Down
$env:INKLING_GROUPED_GATE_UP = '0'   # DFlash 2 verification, Gate+Up
$env:INKLING_PREFILL_SPLIT_K = '0'   # 512-token prefill, Gate+Up and Down
```

`chat.cmd` still uses normal decode by default; DFlash 2 stays opt-in.

### Known issue: DFlash 2 with a large context on 24 GB

With DFlash 2 enabled and the default draft batch, a large `-c` can exceed VRAM. Windows then moves part of the memory to system RAM without an error, and prefill becomes about 7× slower. On the test PC (other applications using about 2.3 GB of VRAM), `-c 13312` was normal and `-c 14336` or larger was slow; the boundary depends on what else uses the GPU. v0.2.2 behaves the same way. Normal decode was not affected up to `-c 17408`.

| v0.2.2, DFlash 2, 4,096-token prefill | `-c` 5,120–13,312 | `-c` 14,336–17,408 |
|---|---:|---:|
| Prefill time | 2.74–2.79 s | 18.9–19.3 s |
| Server memory moved to system RAM | about 0.2 GB | 1.8–2.1 GB |

Workaround: add `--spec-draft-n-ubatch 64`. It reduces the draft compute buffer from 813 MiB to 102 MiB. At `-c 17408` this restored prefill (6.58× faster than without it in paired runs) and decode (1.15×), generated the same token IDs on 16/16 prompts, and passed the 12 scored tasks plus 8/8 retrieval prompts of 8,192 and 16,384 tokens in both v0.2.2 and v0.2.3. At `-c 5120` it costs about 1–1.5% of DFlash 2 prefill speed. The engine's memory fit does not count the draft model; this is the cause and is not fixed in v0.2.3.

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

## Package / パッケージ

Download `inkling-rdna3-windows-gfx1100.zip`, extract it fully, and supply your own target and draft GGUF files. Models are not bundled. Compared with the v0.2.2 ZIP, three runtime files changed: `runtime/bin/ggml-hip.dll` and `runtime/bin/llama-server-impl.dll` were rebuilt, and `runtime/bin/nvfp4_hip.dll` (rdna-nvfp4-gemv v1.12.0, MIT License) was added with its license text, `licenses/rdna-nvfp4-gemv.txt`. `llama-server.exe`, the other runtime libraries, kernel data, launchers and the other license texts are unchanged. The README files, these release notes and `SHA256SUMS.txt` were updated. The measurements above used these binaries. The archive was extracted and smoke-tested in normal and DFlash 2 modes before publication.

`inkling-rdna3-windows-gfx1100.zip` をダウンロードして全て展開し、対象GGUFとドラフトGGUFを別に用意してください。モデルは同梱していません。v0.2.2のZIPから変わったランタイムは3ファイルです。`runtime/bin/ggml-hip.dll` と `runtime/bin/llama-server-impl.dll` を再ビルドし、`runtime/bin/nvfp4_hip.dll`（rdna-nvfp4-gemv v1.12.0、MITライセンス）を追加しました。そのライセンス文書 `licenses/rdna-nvfp4-gemv.txt` も追加しています。`llama-server.exe`、その他のランタイムライブラリ、カーネルデータ、起動スクリプト、他のライセンス文書は変わりません。READMEとこのリリースノート、`SHA256SUMS.txt` を更新しました。上記の測定はこれらのバイナリで行いました。公開前にZIPを展開し、通常デコードとDFlash 2でスモークテストを行いました。

Corrections, if any, are appended here with a date. / 訂正がある場合は、ここに日付と内容を1行で記載します。
