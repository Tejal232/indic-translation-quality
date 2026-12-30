# Evaluation Plan — beyond BLEU

## 1. Why BLEU is misleading here

1. **Reference single-mindedness.** One English reference punishes equally-valid choices ("order cancelled" vs "order was canceled") that a support user experiences as identical. Indic→English morphology inflates this penalty.
2. **Blindness to severity.** A dropped negation ("not eligible for refund") costs the same 1 point of 4-gram precision as a stylistic reorder. The business cares only about the former.
3. **Rewarding fluent-wrong output.** BLEU correlates poorly with adequacy on short e-commerce strings, precisely where hallucinated conditions are expensive.
4. **Script mismatch.** BLEU cannot compare a romanized-Hinglish hypothesis against a native-script reference; the Hinglish slice would be unmeasurable.

We report BLEU only as the *naive baseline metric* to demonstrate metric disagreement: the final results table shows pairs where BLEU improves while COMET and critical-error rate degrade. This is a designed analysis, not an omission.

## 2. Automatic MT metrics

| Metric | Model/impl | Where | Target |
|---|---|---|---|
| COMET | `Unbabel/wmt22-comet-da` | FLORES+ test, 5 languages × 2 dirs | ≥ 0.85 mean; report delta vs NLLB-600M zero-shot |
| chrF | own impl in `eval/metrics.py` (+ sacrebleu cross-check) | same | ≥ 55 on native-script pairs |
| BLEU | same | same | reported, never gated on |
| xCOMET spans | `Unbabel/XCOMET-XL` | 2k subset | span-agreement analysis vs our QE head |

Splits are frozen in week 2 (no FLORES sentences in training; dedup via LaBSE nearest-neighbour check against Samanantar subsample).

## 3. QE metrics

- **AUROC** on post-editing-needed (gold: human MQM ≥ minor severity; pseudo: COMET bands). Target ≥ 0.85. Report AUROC separately on native-script and Hinglish slices.
- **Error-span F1** — span counted as hit at token-Jaccard ≥ 0.5, matched only within the sentence it was predicted for (coordinates are per-sentence token positions). Target ≥ 0.45. Also report *span recall at 80% precision* (operators care: highlighted spans must be trustworthy).
- **Calibration** — ECE ≤ 0.08 after temperature scaling; reliability diagram in `notebooks/`.
- **Gate utility** — simulated editor-hours: with threshold set for ≤ 2% corrected-after-publish rate, report % traffic auto-published (target ≥ 80%) and review-queue precision.

## 4. Human evaluation protocol

- **Set:** 450 outputs (90 per language pair direction sample), adequacy 1–5 + critical-error flag + span comments.
- **Annotators:** builder + 2 Indic-native volunteers; guidelines with MQM severity taxonomy (critical/minor/trivial × accuracy/fluency/terminology).
- **Overlap:** 25% double-annotated. **Agreement gate:** Cohen's κ / Krippendorff's α ≥ 0.60 on span presence and severity class; below gate → collapse to token-level binary, re-annotate 200 items before trusting numbers.
- **Stats:** Wilson 95% intervals on every human rate; no point estimates without CIs in the README results table.
- **Blinding:** annotators never see QE scores or model version while labeling.

## 5. Script / code-switch analysis

- Tokenization fragmentation table: tokens-per-word, BPE cost per 100 chars, OOV-ratio — per script, per model tokenizer (IndicTrans2 spm vs MuRIL sentencepiece). Feeds the claim "romanized input is a harder distribution", quantified.
- Hinglish slice: 300 transliterated items (PHINC-aligned style). Success: COMET drop ≤ 15% vs golden native-script input after week-2 romanization augmentation; report with/without augmentation ablation.
- Baseline comparison points: WMT22 MixMT shared-task setting (Hinglish→English).

## 6. Ablations (week 5)

1. QE trained on pseudo-labels only vs pseudo + human (AUROC/F1 gap = label-noise cost).
2. Human-set size curve: 500 / 1k / 1.8k items.
3. No-romanization-augmentation translator on Hinglish slice.
4. MuRIL vs XLM-R-base encoder for the QE head (if hours allow).

## 7. Reproducibility

Every metric is emitted by `make eval` into `metrics/<run_id>.json` with config hash, dataset version, checkpoint hash; committed to S3 and mirrored in-repo (small JSONs). The README results table is generated from these files — no hand-typed numbers.
