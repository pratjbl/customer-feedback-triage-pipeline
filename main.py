"""Project F — Batch triage entrypoint.

    python main.py --input sample_inputs/feedback_dataset.json --output reports/triage.json --mock
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from classifier_pipeline import ClassifierConfig, ClassifierPipeline


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True,
                    help="JSON file: list of {id, text} feedback entries.")
    ap.add_argument("--output", type=Path, default=Path("reports/triage.json"))
    ap.add_argument("--mock", action="store_true", help="Force lexicon classifier.")
    ap.add_argument("--threshold", type=float, default=0.35)
    args = ap.parse_args(argv)

    raw = json.loads(args.input.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        print("Input must be a JSON list of {id, text} objects.", file=sys.stderr)
        return 2

    cfg = ClassifierConfig(force_mock=args.mock, intent_threshold=args.threshold)
    pipe = ClassifierPipeline(cfg)
    preds = pipe.predict_batch([item["text"] for item in raw])
    rows = []
    for item, p in zip(raw, preds):
        d = p.to_dict()
        d["id"] = item.get("id")
        rows.append(d)
    summary = pipe.triage_summary(preds)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"summary": summary, "predictions": rows}, indent=2),
                           encoding="utf-8")
    print(f"Wrote {len(rows)} predictions to {args.output}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
