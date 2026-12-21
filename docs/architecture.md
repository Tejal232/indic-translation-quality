# Architecture — Indic MT with Learned Quality Estimation

## 1. Design goal

The product is not "a translation model". It is a **publish gate**: every string gets a calibrated risk score, and only low-risk strings are auto-published. The translator exists to feed the gate; the gate exists to protect the brand.

## 2. Components

### 2.1 Input analysis (`src/indic_mt/data/`)

- `scripts.py` — Unicode-range script classification per character/token; script histogram; tokenization-cost analysis (tokens-per-word and BPE cost per 100 chars, per script). The fragmentation study quantifies why romanized input is a separate distribution: Indic scripts fragment 1.5–2.5x more than Latin under the same vocab.
- `romanization.py` — deterministic ITRANS-style transliteration table for Latin→Devanagari expansion plus NFC normalization. Ambiguity (dropped halants/vowel marks) is documented and treated as a *feature* of the input distribution, not a bug: ambiguous expansions are carried as candidates into QE uncertainty rather than silently resolved.
- `codeswitch.py` — token-level language tagging by script + optional lexicon; code-switch density per sentence; a `prepare_for_mt` pipeline that classifies input as `pure_native`, `pure_romanized`, or `mixed` and applies pair-appropriate normalization.

### 2.2 Translator (`src/indic_mt/models/translator.py`)

- Base: `ai4bharat/indictrans2-indic-en-dist-200M` / `indictrans2-en-indic-dist-200M`, LoRA (r=16, alpha=32, attention+ff projections).
- Budget: fp16 + LoRA at max_len 128 ≈ 6–8 GB activation+weight footprint → fits one Kaggle T4 (16 GB) with batch 8. Measured throughput assumption: ~2–4k pairs/hour → 3–5 h per direction for 150k pairs.
- Resume-safety: checkpoints pushed to HF Hub each epoch (mandatory — Kaggle containers are ephemeral).
- Interface: `TranslatorBackend.translate(texts, source, target) -> list[str]`. Production path is the fine-tuned backend; tests and dev use `FakeTranslator`.

### 2.3 Quality estimation head (`src/indic_mt/models/quality.py`)

- Encoder: `google/muril-base-cased` (180M, cased, native coverage of all 10 Indic scripts + Latin).
- Two heads on the same encoder:
  1. **Sentence head** — binary "post-editing needed", trained on COMET-percentile pseudo-labels + human gold set (1.8k sentences, double-annotated 25%).
  2. **Token head** — BIO error-span tagging from XCOMET span hypotheses + human MQM spans. Subword tags projected to word spans.
- Outputs: `QEPrediction(sentence_risk: float, spans: list[ErrorSpan], model_version: str)`.
- Calibration: temperature scaling on the validation split; thresholds chosen on the human gold set with Wilson intervals, not on pseudo-labels.

### 2.4 Gate (`gate_decision` in `quality.py`)

- `risk < tau_pub` → auto-publish (target band: 80–95% of traffic)
- `tau_pub ≤ risk < tau_block` → review queue, spans highlighted
- `risk ≥ tau_block` → retranslate with wider beam or escalate; never silently published.
- Thresholds live in config; a weekly job recomputes them if the review-outcome log shows miscalibration (published-then-corrected rate > 2%).

### 2.5 API + serving (`src/indic_mt/api/`, Docker Compose)

- FastAPI, CPU-only inference (torch CPU wheels; 200M fp16/int8 and 180M encoders run comfortably on 8 vCPU).
- Endpoints: `POST /v1/translate` (batch ≤ 32), `GET /healthz`, `GET /stats`, `POST /v1/reviews` + `GET /v1/reviews` (queue; Redis-backed when `REDIS_URL` set, in-memory otherwise — Compose wires Redis).
- Latency budget (64-token string): analysis 5 ms, translation 250–450 ms CPU / ~80 ms T4, QE 40 ms, gate+queue < 5 ms → p95 ≤ 900 ms.
- Scaling: stateless replicas + dynamic batch window (8 items / 30 ms); ~30 req/s per 8-vCPU box.

### 2.6 Storage & cloud

- S3 (only AWS service): checkpoints mirror, metric JSONs, gold-set snapshots. Ceilings: ≤ 5 GB, lifecycle delete of non-versioned objects after 90 days, Budget alarm at $1/month. No EC2/Lambda GPU — everything else is local Docker or Kaggle.

## 3. Data flow

```
raw text → script/code-switch analysis → normalization → translator
        → QE heads → gate → {publish | review queue | retranslate}
        → (review outcomes logged → weekly threshold recalibration)
```

## 4. Monitoring

| Signal | Alarm condition |
|---|---|
| p50/p95 latency | p95 > 1.5x budget for 30 min |
| QE score histogram | population mean shift > 2σ vs calibration day |
| Auto-publish rate | outside 80–95% band |
| Corrected-after-publish rate | > 2% weekly (threshold recalibration) |
| Script mix of traffic | romanized share ±10pp (distribution shift) |
| Translator empty/degenerate output rate | > 0.5% |

## 5. Failure modes (serving layer)

- Model load failure at boot → `/healthz` returns non-200, container restart policy handles; no partial serving.
- Redis down → queue falls back to in-memory + responses carry `degraded: true`; alarm fires.
- CUDA absent / OOM → backend selection is env-driven; CPU path is always implemented.
- Malformed/oversized input → 422 before any model call; token-length guard post-normalization.
