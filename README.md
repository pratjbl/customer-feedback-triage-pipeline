# Project F — Joint Sentiment & Intent Analysis Pipeline

A dual-head classification pipeline that, for every customer feedback
record, predicts:

1. **Sentiment** (single-label over 5 classes)
2. **Intent** (multi-label over 8 support categories)

Designed to power automated support triage.

## Layout

```
Customer Feedback Triage Pipeline/
├── main.py                  # Batch triage CLI
├── classifier_pipeline.py   # RoBERTa dual-head + mock fallback
├── requirements.txt
└── sample_inputs/
    └── feedback_dataset.json
```

## Quick start

```bash
cd "Customer Feedback Triage Pipeline"
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # optional; mock fallback works offline

python main.py --input sample_inputs/feedback_dataset.json \
               --output reports/triage.json --mock
```

The output JSON contains per-record predictions plus a triage summary:

```json
{
  "summary": {
    "total": 12,
    "by_sentiment": {"very_negative": 3, "neutral": 4, "very_positive": 5},
    "by_intent":    {"Bug Report": 2, "Refund": 1, "Feature Request": 2, ...},
    "priority_queue": [{"id": "tk-002", ...}, {"id": "tk-003", ...}]
  },
  "predictions": [...]
}
```

## Intent taxonomy (8 categories)

`Refund`, `Feature Request`, `Complaint`, `Bug Report`, `Billing Issue`,
`Account Access`, `Praise`, `General Inquiry`.

## Architecture

| Component | Detail |
|-----------|--------|
| Encoder | RoBERTa (`roberta-base` by default; override via `ENCODER_MODEL`). |
| Heads | Two linear projections on the `[CLS]` representation: a 5-way softmax for sentiment, an 8-way sigmoid (multi-label) for intent. |
| Triage | Records flagged as `very_negative`/`negative` AND tagged with `Bug Report`/`Billing Issue`/`Account Access`/`Refund` are surfaced as the priority queue. |
| Fallback | Lexicon + keyword regex classifier is used when `transformers` is unavailable or `FORCE_MOCK=1`. |

## Environment variables

| Var | Purpose |
|-----|---------|
| `ENCODER_MODEL` | HF encoder id (default `roberta-base`). |
| `WEIGHTS_PATH` | Path to a `torch.save` checkpoint with `encoder`/`sentiment_head`/`intent_head` state dicts. |
| `FORCE_MOCK` | `1` to use the lexicon fallback. |
