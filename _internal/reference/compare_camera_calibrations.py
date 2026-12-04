"""Render matched-scale 8x8 maps and compare two camera calibrations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from build_calibration_spatial_report import METRICS, STATS, _render


def _metrics(report):
    return report["heldout_evaluation"]["metrics"]


def run(new_path, reference_path, output):
    new = json.loads(Path(new_path).read_text(encoding="utf-8-sig"))
    reference = json.loads(Path(reference_path).read_text(encoding="utf-8-sig"))
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    grids = {"new": new["heldout_evaluation"]["spatial_grid_8x8"],
             "reference": reference["heldout_evaluation"]["spatial_grid_8x8"]}
    size = new["image_size"]
    for metric in METRICS:
        for field in STATS:
            upper = max(float(row[field]) for rows in grids.values() for row in rows
                        if row["metric"] == metric and row.get(field) is not None)
            for name, rows in grids.items():
                _render(rows, metric, field,
                        output / name / "spatial_8x8" / metric / f"{field}_px.png",
                        size, upper=upper, subtitle=f"{name} | image {size[0]}x{size[1]}")
    comparison = {"schema": "camera-calibration-comparison/v1",
                  "validation_dataset": new.get("sessions") or reference.get("validation_dataset"),
                  "board_note": "only calibration parameters are taken from the reference files; their original board was 9.2 cm / 2.76 cm, while this validation estimates poses from the current 8.8 cm / 2.64 cm board observations",
                  "metrics": {}}
    for metric in METRICS:
        a, b = _metrics(new)[metric], _metrics(reference)[metric]
        comparison["metrics"][metric] = {
            "new": a, "reference": b,
            "new_minus_reference_px": {key: float(a[key]) - float(b[key])
                                        for key in ("mean", "rms", "p95")},
            "rms_improvement_percent": round(100 * (float(b["rms"]) - float(a["rms"])) / float(b["rms"]), 3),
        }
    new_rms = np.mean([_metrics(new)[m]["rms"] for m in METRICS])
    ref_rms = np.mean([_metrics(reference)[m]["rms"] for m in METRICS])
    comparison["summary"] = {"new_four_type_mean_rms_px": float(new_rms),
                              "reference_four_type_mean_rms_px": float(ref_rms),
                              "new_improvement_percent": round(float(100 * (ref_rms-new_rms)/ref_rms), 3),
                              "better": "new" if new_rms < ref_rms else "reference"}
    path = output / "camera_comparison.yaml"
    path.write_text(yaml.safe_dump(comparison, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--new",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args(); print(run(args.new,args.reference,args.output))


if __name__=="__main__": main()
