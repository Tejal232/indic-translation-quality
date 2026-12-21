# Indic MT + Learned Quality Estimation — Ship-Grade Localisation for Indian Language Content

Fine-tuned IndicTrans2 for five Indic–English pairs behind a FastAPI service, with a MuRIL-based quality-estimation head that decides — with calibrated risk scores — which translations are safe to publish without a human editor.

## Problem statement, target user, business impact

Indian D2C brands, fintechs, and SaaS support teams localise thousands of short strings daily — ticket replies, order status copy, product descriptions, WhatsApp templates — into Hindi, Bengali, Tamil, Telugu, and Marathi. Their current options are generic cloud MT (unauditable, no publish gate) or human translators (₹2–4 per word, days of turnaround). The failure mode that costs money is not average quality; it is the rare catastrophic error: a dropped discount condition, an inverted warranty claim, a mistranslated dosage published to 200k customers. Translation memory and glossaries do not catch this; a learned quality estimator that scores every output and blocks unsafe ones does.

Target user: localisation and support-ops leads at mid-size Indian companies who need 95%+ of auto-translated strings to be publishable and the remaining 5% routed to editors with error spans highlighted. Business impact: editors move from re-translating everything to fixing flagged spans. QE-gated pipelines are claimed to give 2–4x editor throughput; this project tests that claim on Indic content, where no such gate exists today.

## Why this is L4-level

L1–L3 work calls an MT API. This project owns the full research-to-serving loop: (1) compute-constrained model selection and LoRA fine-tuning of a 200M-parameter multilingual NMT model inside free-tier GPU limits, with explicit memory/hours budgeting; (2) a two-headed QE model (sentence-level risk + token-level error-span detection) trained on COMET/XCOMET-derived pseudo-labels and a hand-annotated MQM gold set — this is error *localisation*, not scoring; (3) a distribution problem nobody hands you clean: romanized and code-switched Hinglish input, requiring normalization and a script-aware tokenization cost study that feeds back into data augmentation; (4) evaluation that treats BLEU as the naive baseline it is and builds COMET/chrF/AUROC/error-span-F1 plus a human protocol with inter-annotator agreement gates; (5) a serving design where the QE head is the product (latency budget split, calibrated thresholds, monitoring for score drift). Choosing what *not* to do under a hard $0/compute constraint — and defending it with numbers — is the core L4 signal.

## Datasets

All verified, all free, license-checked:

- **Samanantar** (`ai4bharat/samanantar` on Hugging Face): 46M English–Indic pairs, 11 languages; we subsample per-pair and filter by LaBSE-score metadata shipped with v0.3. Primary training corpus.
- **IndicTrans2 / BPCC** (github.com/AI4Bharat/IndicTrans2): Bharat Parallel Corpus Collection covering the 22 scheduled languages; used for the domain-matched eval slice and to confirm our base checkpoint lineage.
- **FLORES+** (`facebook/flores`, `openlanguagedata/flores_plus` on HF): held-out dev/test for all five languages, never mixed with training.
- **PHINC** (via AI4Bharat indicnlp catalog): 13,738 code-mixed Hinglish–English pairs — our Hinglish→English eval and augmentation source.
- **Aksharantar** (AI4Bharat): 26M Indic–Latin transliteration pairs for romanization augmentation; **GLUECoS** for code-switch language-ID sanity checks.
- **WMT22 MixMT task** (statmt.org/wmt22): Hinglish–English shared-task setting and baselines to position against.

## Labeling plan

QE needs labels beyond "good/bad". Plan:

1. **Pseudo-labels at scale (automated):** translate 30k held-out source sentences, score with `Unbabel/wmt22-comet-da`; XCOMET (`Unbabel/XCOMET-XL`, inference-only on Kaggle P100) supplies span-localized error hypotheses. Label "post-editing needed" via COMET percentile bands — cheap, noisy, high-volume.
2. **Human gold set:** ~1,800 sentence pairs (300–400/language) annotated with MQM spans by me plus 2 volunteer Indic-native linguists ($0 cash). Double-annotated overlap: 25%.
3. **Agreement gate:** Cohen's kappa / Krippendorff's alpha ≥ 0.60 on span presence before trusting the gold set; below that, collapse span granularity to token-level severity classes and re-annotate 200 items.
4. **Romanized Hinglish set:** 300 items transliterated from Samanantar Hindi via Aksharantar-style rules + manual filtering, annotated for whether the pipeline recovers the meaning (pass/fail), giving the code-switch feature its own eval slice.

## System architecture

```mermaid
flowchart LR
    A[Raw input text] --> B{Script + code-switch analysis}
    B -- Devanagari/Bengali/... --> E[Normalizer]
    B -- Romanized Latin --> C[Romanization normalizer ITRANS-table]
    C --> E
    B -- Mixed --> D[Token tagging + density features] --> E
    E --> F[Translator: IndicTrans2 dist-200M + LoRA]
    F --> G[QE head: MuRIL-base sentence risk + error spans]
    G --> H{Calibrated gate}
    H -- risk < tau_pub --> I[Publish]
    H -- middle band --> J[Human review queue + highlighted spans]
    H -- risk > tau_block --> K[Re-translate / escalate]
    F -.-> L[Redis review cache]
    J --> L
    G --> M[Metrics + drift monitoring]
```

The gate is the product; everything upstream exists to feed it (full detail in `docs/architecture.md`).

## Tech stack

Python 3.11, PyTorch, Hugging Face Transformers + PEFT (LoRA), datasets; FastAPI + Uvicorn; Docker Compose for local serving (API + Redis); pytest + ruff. AWS: **S3 only** — artifact/checkpoint storage with a hard budget: ≤ 5 GB Standard (~$0.12/month) guarded by a lifecycle rule deleting non-versioned files after 90 days and an AWS Budget alarm at $1/month. Training runs are 100% free-tier; if a second service is unavoidable it is CloudWatch Logs at ≤ 1 GB/month ingest, not EC2/GPU anything.

## Models, baselines, and rationale for each

- **Production translator: IndicTrans2 `ai4bharat/indictrans2-indic-en-dist-200M` (+ en-indic counterpart), LoRA r=16.** Rationale: strongest Indic lineage (IndicTrans2 is SOTA on 22 scheduled languages), and at 200M params, fp16 LoRA fine-tuning with max_len 128 sits around 6–8 GB — fits one Kaggle T4 (16 GB) with batch 8, and roughly 3–5 h per direction. Ten directions × 4 h = ~45 h, well inside the 5-week free budget. The 1B checkpoints exist but cost 4x+ hours and buy little on short support-domain strings.
- **Baseline A: `facebook/nllb-200-distilled-600M` zero-shot.** Rationale: the honest "what does generic multilingual give you" bar; also the LoRA ablation if hours survive.
- **Baseline B: word-level dictionary + phrase-memory system** (pure Python, in `src/indic_mt/models/baselines.py`). Rationale: proves learned QE correlates beyond trivial overlap signals, and gives a latency floor.
- **QE head: `google/muril-base-cased` (180M), two heads** — binary "post-editing needed" + BIO error-span tagging over subword tokens projected to words. Rationale: MuRIL is Indic-pretrained, its tokenizer handles all our scripts natively, and 180M trains in fp16 on a T4 in hours, not days. XCOMET is used offline as label generator/reference metric, not online (3.5B is inference-heavy).
- **Reference metric: `Unbabel/wmt22-comet-da`**; XCOMET-XL for span-consistency analysis on a 2k subset.

## Evaluation metrics, error analysis, success targets

**Why BLEU is misleading here:** BLEU compares n-grams against one English reference; for Indic→English it punishes valid synonym/borrowing choices ("delivery" vs "shipping") while being blind to the errors that matter — dropped negation, deleted numbers, honorifics flattened. It also silently rewards fluent-but-wrong output and cannot score romanized input against native-script references. We report it only to demonstrate the gap: a model can win +2 BLEU while its error-span F1 and critical-error rate get worse.

Metrics and targets (Indic↔English, 5 languages):

- **COMET ≥ 0.85** mean on FLORES+ per-pair (vs zero-shot NLLB-600M delta reported too); **chrF ≥ 55** native-script pairs.
- **QE AUROC ≥ 0.85** for post-editing-needed detection on the human gold set; calibration ECE ≤ 0.08 at chosen thresholds.
- **Error-span F1 ≥ 0.45** (span-level, Jaccard ≥ 0.5 hit rule) — deliberately modest: Indic QE span data barely exists; an honest 0.45 beats an unfalsifiable 0.8.
- **Human eval:** 3 annotators rate 450 outputs adequacy/commentary; target ≥ 92% adequacy ≥ 4/5 on gated-publish slice; agreement α ≥ 0.6.
- **Hinglish slice:** COMET drop after romanized augmentation ≤ 15% vs golden native-script input; report the script/tokenization fragmentation table (expected: Indic scripts cost 1.5–2.5x more tokens than Latin for the same word — quantified, not guessed).
- **Error analysis:** every gold-set error tagged with MQM taxonomy; top-3 error types per language drive week-5 targeted augmentation.

## Deployment design (latency, cost, scaling, monitoring)

Docker Compose locally: `api` (FastAPI, Uvicorn, CPU) + `redis` (review queue). 200M translator in fp16 CPU int8: ~250–450 ms for 64-token strings; MuRIL QE ~40 ms; end-to-end budget **p95 ≤ 900 ms**, target 600 ms. Throughput scales by stateless replicas behind one nginx hop — a single 8-vCPU box holds ~30 req/s with dynamic batching (batch 8, 30 ms wait). Cost: $0 compute during the project (local Docker); production sizing quoted as one g5.xlarge-class instance ≈ $1.0/h or int8 CPU-only ≈ $0.15/h at 10 req/s — out of project scope. Monitoring: request latency histograms, QE score distribution (population mean shift > 2σ ⇒ drift alarm), auto-publish rate (outside 80–95% band ⇒ threshold re-calibration job), script mix of incoming traffic, and weekly sampled COMET audit of published outputs. All artifact versioning: model cards + metric JSONs in S3 (ceiling above).

## Risks, failure modes, mitigations

- **GPU quota lost mid-training** (Kaggle resets weekly; sessions cap ~12 h): every training script checkpoints to HF Hub after each epoch and is resume-safe; week plan never spends > 26 of 30 h.
- **Pseudo-label noise poisons QE:** gate pseudo-labels behind COMET percentile bands + agreement-verified human set; report QE trained on 500 vs 1.5k human items to show the noise–volume tradeoff.
- **Romanization ambiguity** (halants/vowel marks unrecoverable; "namaste" → नमस्ते vs नमासते): treat as probabilistic upstream, keep normalization reversible, and evaluate Hinglish as its own slice rather than mixing into headline metrics.
- **QE overconfidence on out-of-domain copy:** temperature-scale before thresholding; abstain band routes to review; drift monitor on score histogram.
- **Small human eval → noisy numbers:** pre-registered sample sizes, Wilson intervals on all human metrics, no claims without CIs.
- **Scope creep to 22 languages:** five pairs are the contract; untested languages are stretch-only.

## Week-by-week plan (1-5)

1. **W1 — Foundations (0–4 GPU h):** repo, CI, config, data loaders for Samanantar/FLORES+, romanization + script/code-switch modules with tests, FastAPI skeleton with fake backends, Compose up. Kaggle environment smoke-run of model loading.
2. **W2 — Data (≈10 GPU h):** per-pair subsampling (~150k/dir) + LaBSE filtering, Hinglish augmentation (Aksharantar-style), dev/test freeze, tokenizer fragmentation report.
3. **W3 — Translation (≈45 GPU h):** LoRA fine-tune 10 directions on IndicTrans2-dist-200M (T4), NLLB-600M zero-shot baselines, COMET/chrF/BLEU table, pick per-pair checkpoints by dev COMET.
4. **W4 — QE + human eval (≈15 GPU h):** XCOMET pseudo-labels, MuRIL two-head training, AUROC/F1/ECE, 1.8k MQM annotation sprints (off-GPU time), agreement computation.
5. **W5 — Serve + write-up (≈10 GPU h):** latency profiling, threshold calibration on gold set, monitoring hooks, README metrics table filled with real numbers, ablations (no-augmentation QE, romanized-input), resume bullets validated.

Total ≈ 80–85 GPU h vs 150 h available (5 × 30 Kaggle h) — 45% reserve for reruns.

## Repository layout

```
indic-translation-quality/
├── README.md
├── docs/                    # architecture.md, evaluation-plan.md
├── notebooks/               # kaggle entrypoints (week-1 smoke test first)
├── configs/                 # training yaml per pair
├── data/                    # gitignored; raw/ derived/ gold/
├── src/indic_mt/
│   ├── config.py            # env-driven settings, pair registry
│   ├── data/                # romanization, codeswitch, scripts
│   ├── models/              # translator, quality, baselines
│   ├── eval/                # metrics, agreement, human_eval
│   └── api/                 # FastAPI app, schemas
├── tests/                   # behavior-named pytest suite
├── Dockerfile  docker-compose.yml  Makefile  pyproject.toml  requirements.txt
└── .github/workflows/ci.yml
```

## Resume bullets (exactly two, quantified, phrased as targets)

- Target: fine-tune a 200M multilingual NMT model on 10 Indic–English directions using only free-tier GPUs (Kaggle T4, ≤26 h/week), reaching ≥0.85 COMET and ≥55 chrF versus NLLB-200-600M zero-shot, with 13.7k-pair Hinglish and 26M transliteration corpora for code-switched robustness.
- Target: ship a learned quality gate (MuRIL-base, AUROC ≥0.85 post-edit detection, ≥0.45 MQM error-span F1, human κ ≥0.60) in Docker Compose that automates ≥80% of publish decisions at p95 ≤900 ms, cutting human editing to flagged spans only.

## Stretch goals

- LoRA the IndicTrans2 1B on the two highest-volume pairs (hi, bn) and chart the quality-vs-GPU-hours Pareto frontier.
- Add Kannada/Malayalam via the same registry to prove pair-extension costs < 1 day each.
- Constrained decoding with brand glossary (term forcing) and QE-driven retranslation with adjusted beam.
- Fine-tune a CometKiwi-style reference-free QE variant and compare AUROC against the MuRIL head.
- Open-source the 1.8k MQM gold set with full annotation guidelines — if the agreement gate passes, that dataset is the most reusable artifact here.
