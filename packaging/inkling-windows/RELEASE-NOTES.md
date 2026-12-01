# Inkling RDNA3 v0.2.2 — Windows gfx1100

## v0.2.2: optional DFlash 2, scored generation check

Tested on **AMD Radeon RX 7900 XTX, Windows 11**, using Inkling-2-Mini-UD-Q4_K_M and the Q8_0 DFlash 2 draft. Python and Japanese scored tasks: **12 cases x 2 repetitions per mode**, with 512/4096 input-token budgets (actual inputs 469–506 / 4059–4094 tokens), Batch 1, greedy decoding, a **512-token output limit**, and natural EOS. Context 5120, prefill batch/ubatch 512, F16 KV, Flash Attention on, normal clocks; DFlash draft maximum 7. Both modes passed **24/24** generations.

**Median speed of passing generations: normal decode 50.97 tok/s → DFlash 2 164.76 tok/s.** This is decode throughput on these scored tasks, not prefill, loading time, or a general speed guarantee. Generated answers were 58–294 tokens long. Complete background paragraphs and the final task were preserved. The GGUF chat template used numeric reasoning_effort=0 and an explicit assistant text-response header. Failed or length-limited outputs are excluded from speed statistics but retained in pass-rate denominators. Two alternating execution blocks were used.

All 24 paired outputs had identical generated token IDs in this check. **Enabling DFlash 2 can produce output that differs in part from normal decode.** Divergence has already been observed on long inputs. This small scored check does not remove that known issue. Disable it with `--spec-type none` and remove all `--spec-draft-*` arguments. `chat.cmd` continues to default to normal decode.

Earlier approximately 174 tok/s figures from repetitive/unscored raw prompts are historical diagnostics, not release performance evidence. The previous v0.2.1 measurements below, where present, are separate historical benchmarks and do not describe this DFlash 2 check. No experimental divergence-alignment or residual-mix patch is included.

## v0.2.2：選択式DFlash 2と採点付き生成の確認

測定環境：**AMD Radeon RX 7900 XTX、Windows 11**。Inkling-2-Mini-UD-Q4_K_M、Q8_0のDFlash 2ドラフトを使用。課題は**Python・日本語の採点課題12件×2回（各方式）**。入力予算512／4,096トークン（実入力469～506／4,059～4,094）、Batch 1、greedy、**出力上限512トークン**、EOSで自然終了。コンテキスト5120、prefill batch／ubatch 512、F16 KV、Flash Attention有効、通常クロック、ドラフト最大幅7。合格率は両方式とも **24/24**。

**合格した生成の速度中央値：通常デコード 50.97 tok/s → DFlash 2 164.76 tok/s**。

この課題でのデコード速度であり、prefill・読み込み時間や一般的な速度向上の保証ではありません。生成長は58～294トークン。背景段落・最終指示を途中で切らず、GGUFのチャットテンプレートに数値のreasoning_effort=0と回答用ヘッダーを明示しました。誤答・出力上限での打ち切りは速度集計から除外し、合格率の分母には残します。実行順を交互にした2ブロックで測定しました。

今回の24組は生成IDが全一致しましたが、長い入力では分岐を確認済みです。**DFlash 2を有効にすると、通常デコードと出力が一部異なる場合があります。** 完全に同じ出力が必要な場合は、サーバーを停止し、`--spec-type none`を指定して`--spec-draft-*`を外して再起動してください。`chat.cmd`の既定は通常デコードのままです。

以前の約174 tok/s等は「繰り返し出力での測定値／未採点の診断値」として保存し、このリリースの速度の根拠には使いません。以下に残るv0.2.1の測定値は別条件の過去記録です。分岐対処・残差混合の実験パッチは含めません。

## Package and source

This release repackages the November 30 release-check based candidate with corrected documentation. Runtime binaries, launcher scripts, libraries, kernel packs and licenses are unchanged. Only README/release-note content and the dependent SHA256SUMS manifest differ from the December 1 candidate. DFlash 2 support is opt-in; no defaults changed and no new runtime compilation was performed.

Download `inkling-rdna3-windows-gfx1100.zip`, extract it fully, and supply your own target and draft GGUF files. Models are not bundled. See the included English/Japanese README for DFlash 2 enable/disable commands. Source code at this tag includes the already-validated DFlash 2 support, without the isolated divergence experiments.

Known issue: DFlash 2 on/off output mismatch remains under investigation. Native Linux and other GPUs were not validated for this Windows package.

The archive was extracted and a scored Python task was smoke-tested in normal and DFlash 2 modes before publication. Per-file hash verification and smoke-test results accompany the release.
