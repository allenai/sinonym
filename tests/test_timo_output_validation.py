"""Outputs built with ``.construct()`` must still pass the models' own validation.

The resolver skips validation on its hot path, so a non-string field or an illegal
reason/provenance/action combination would otherwise reach callers silently.
"""

import csv
import json
from pathlib import Path

from sinonym.timo.interface import Instance, Prediction, Predictor, SourceAuthorFields

DATA_DIR = Path(__file__).parent / "data"
PAPER_SIZE = 8


def _csv_sources(name: str) -> list[SourceAuthorFields]:
    with (DATA_DIR / name).open(encoding="utf-8", newline="") as handle:
        return [
            SourceAuthorFields(first_name=row["first"], middle_names=row["middle"], last_name=row["last"])
            for row in csv.DictReader(handle)
        ]


def _instances() -> list[Instance]:
    singles = [*_csv_sources("name_regression_cases.csv"), *_csv_sources("source_repair_cases.csv")]
    papers = [singles[start : start + PAPER_SIZE] for start in range(0, len(singles), PAPER_SIZE)]
    instances = [Instance(pp_authors=[source]) for source in singles]
    # the same rows as multi-author papers, with and without a VYS pool, reach the paper-context paths
    instances += [Instance(pp_authors=paper) for paper in papers]
    instances += [Instance(pp_authors=paper, vys_other_names=[source.full_name() for source in singles[:40]]) for paper in papers]
    for line in (DATA_DIR / "reviewed_source_pattern_assignments.jsonl").read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        # a reviewed row comes with its paper peer when the rule needs one
        rows = [record["source"], *([record["peer"]] if "peer" in record else [])]
        instances.append(
            Instance(
                pp_authors=[
                    SourceAuthorFields(first_name=first, middle_names=middle, last_name=last, suffix=suffix or None)
                    for first, middle, last, suffix in rows
                ],
            ),
        )
    for line in (DATA_DIR / "timo_parity" / "requests.jsonl").read_text(encoding="utf-8").splitlines():
        instances.append(Instance.parse_obj(json.loads(line)["request"]))
    return instances


def test_every_constructed_output_passes_model_validation(predictor: Predictor) -> None:
    instances = _instances()
    predictions = predictor.predict_batch(instances)

    assert len(predictions) == len(instances)
    for prediction in predictions:
        # parse_obj runs StrictStr and the legal-decision root validator that construct() skipped
        assert Prediction.parse_obj(prediction.dict()) == prediction
