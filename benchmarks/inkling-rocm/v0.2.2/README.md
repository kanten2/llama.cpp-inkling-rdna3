# v0.2.2 scored generation check

Measured 2026-12-01 on RX 7900 XTX / Windows 11 Pro Insider Preview 10.0.28120, normal clocks. Target: Inkling-2-Mini-UD-Q4_K_M; Q8_0 Inkling DFlash 2 draft. Twelve Python/Japanese cases (six tasks at two input budgets), two alternating runs per mode. Both modes passed 24/24. Medians of passing generations: normal 50.97 tok/s; DFlash 2 164.76 tok/s. No unqualified speed multiplier is claimed.

Batch 1, greedy, seed 42, output limit 512, natural EOS; actual outputs 58–294 tokens. Input budgets 512/4096; actual inputs 469–506 / 4059–4094. Context 5120, batch/ubatch 512, F16 KV, Flash Attention on, draft maximum 7. GGUF chat template with numeric reasoning_effort=0 and explicit assistant text-response header. Failed or length-limited generations remain in pass-rate denominators but are excluded from speed statistics. Decode time excludes prefill and loading. These are small scored tasks with artificial background paragraphs, not a broad quality or throughput guarantee.

Python tasks: group_expired, stable_unique, merge_counts (six functional test cases each, checking input preservation). Japanese tasks: filter, route, schedule (expected parsed JSON). The input task and template are not truncated. All 24 paired outputs matched token IDs; divergence is still known on long inputs. Disable DFlash 2 with --spec-type none and remove all --spec-draft-* arguments when matching normal decode is required.

- [Full prompts, outputs, token IDs, checks and timings](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/scored-benchmark.json)
- [Package verification and extracted-package smoke test](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/download/v0.2.2/release-validation.json)
- [Chart values](data.json)

The chart uses the established white/gray/red template and a zero-based common axis. Reproduce the English/Japanese PNGs with Python and Matplotlib:

```powershell
python benchmarks/inkling-rocm/v0.2.2/render.py --font C:/Windows/Fonts/meiryo.ttc
```

Earlier raw-prompt figures near 174 tok/s are withdrawn as performance evidence because of repetitive/unscored output. The published v0.2.2 ZIP, tag, binaries and defaults are unchanged by this documentation update.
