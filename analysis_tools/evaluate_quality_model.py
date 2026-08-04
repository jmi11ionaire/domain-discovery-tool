"""Evaluate versioned assessments against independent reviewer labels."""

from __future__ import annotations

import argparse
import csv
import sqlite3
from collections.abc import Mapping
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB_PATH = PROJECT_ROOT / "domain_discovery.db"
VALID_LABELS = {"approve", "reject", "review"}


def load_labels(path: Path) -> dict[str, str]:
    labels: dict[str, str] = {}
    with path.open(newline="") as source:
        for row in csv.DictReader(source):
            domain = (row.get("domain") or "").strip().lower()
            label = (row.get("review_label") or "").strip().lower()
            if not domain:
                continue
            if label not in VALID_LABELS:
                raise ValueError(
                    f"invalid review_label for {domain}: {label!r}; expected approve, reject, or review"
                )
            labels[domain] = label
    return labels


def load_latest_assessments(
    db_path: Path, model_version: str
) -> dict[str, dict[str, object]]:
    if not db_path.exists():
        raise FileNotFoundError(f"assessment database not found: {db_path}")
    with sqlite3.connect(db_path) as connection:
        rows = connection.execute(
            """
            SELECT domain, status, score
            FROM assessment_events AS event
            WHERE score_model_version = ?
              AND id = (
                  SELECT MAX(latest.id)
                  FROM assessment_events AS latest
                  WHERE latest.domain = event.domain
                    AND latest.score_model_version = event.score_model_version
              )
            """,
            (model_version,),
        ).fetchall()
    return {
        domain: {"status": status, "score": float(score)}
        for domain, status, score in rows
    }


def evaluate_predictions(
    labels: Mapping[str, str],
    assessments: Mapping[str, Mapping[str, object]],
) -> dict[str, object]:
    """Calculate binary decision metrics; exclude explicit review labels."""

    counts = {"tp": 0, "fp": 0, "tn": 0, "fn": 0}
    missing = []
    review_labels = 0

    for domain, label in labels.items():
        if label == "review":
            review_labels += 1
            continue
        assessment = assessments.get(domain)
        if assessment is None:
            missing.append(domain)
            continue
        predicted_approve = assessment.get("status") == "approved"
        actual_approve = label == "approve"
        if predicted_approve and actual_approve:
            counts["tp"] += 1
        elif predicted_approve and not actual_approve:
            counts["fp"] += 1
        elif not predicted_approve and actual_approve:
            counts["fn"] += 1
        else:
            counts["tn"] += 1

    evaluated = sum(counts.values())
    precision_denominator = counts["tp"] + counts["fp"]
    recall_denominator = counts["tp"] + counts["fn"]
    specificity_denominator = counts["tn"] + counts["fp"]
    return {
        **counts,
        "evaluated": evaluated,
        "missing": missing,
        "review_labels": review_labels,
        "precision": counts["tp"] / precision_denominator
        if precision_denominator
        else None,
        "recall": counts["tp"] / recall_denominator if recall_denominator else None,
        "specificity": counts["tn"] / specificity_denominator
        if specificity_denominator
        else None,
        "accuracy": (counts["tp"] + counts["tn"]) / evaluated if evaluated else None,
    }


def _format_metric(value: object) -> str:
    return "n/a" if value is None else f"{float(value):.1%}"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare one versioned inventory-quality model with independent labels."
    )
    parser.add_argument(
        "labels", type=Path, help="CSV using the inventory-quality label schema"
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--model-version", default="inventory-quality-v2")
    args = parser.parse_args()

    labels = load_labels(args.labels)
    assessments = load_latest_assessments(args.db, args.model_version)
    result = evaluate_predictions(labels, assessments)

    print(f"Model: {args.model_version}")
    print(f"Evaluated labels: {result['evaluated']}")
    print(f"Review-only labels: {result['review_labels']}")
    print(f"Missing assessments: {len(result['missing'])}")
    print(f"Precision: {_format_metric(result['precision'])}")
    print(f"Recall: {_format_metric(result['recall'])}")
    print(f"Specificity: {_format_metric(result['specificity'])}")
    print(f"Accuracy: {_format_metric(result['accuracy'])}")
    print(
        "Confusion counts: "
        f"TP={result['tp']} FP={result['fp']} TN={result['tn']} FN={result['fn']}"
    )
    if result["missing"]:
        print("Missing domains: " + ", ".join(result["missing"][:20]))


if __name__ == "__main__":
    main()
