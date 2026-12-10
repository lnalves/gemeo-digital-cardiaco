"""Tune the probability threshold of configuration C (classifier alone, confident beats) on DS1 (D-38)."""

import argparse
import csv
from pathlib import Path

from cardiac_twin.config import ROOT, add_config_argument, load_config
from cardiac_twin.data.splits import get_splits, tuning_records
from cardiac_twin.evaluation.tuning import tune_baseline
from cardiac_twin.model.inference import BeatClassifier
from cardiac_twin.runs import create_run, write_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_config_argument(parser)
    parser.add_argument("--run", type=Path, default=None, help="classifier run (default: server.model_run)")
    args = parser.parse_args()
    cfg = load_config(args.config)
    model_run = (args.run or ROOT / cfg.server.model_run).resolve()
    records = tuning_records(get_splits(cfg.data), cfg.profile.tuning_split)

    out = create_run(cfg, "tune_baseline", extra={"model_run": model_run.name, "records": list(records)})
    classifier = BeatClassifier.load(model_run, cfg.data.classes, cfg.model.batch_size)
    summary, table = tune_baseline(cfg, classifier, records, ROOT / cfg.data.raw_dir)
    with open(out / "tuning.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    write_json(out / "metrics.json", {"model_run": model_run.name, "records": list(records), **summary})

    a = summary["classifier_alone"]
    print(f"run: {out}")
    print(f"A (classificador isolado): FP={a['fp']}  Se S+V={a['sensitivity_sv']:.3f}")
    if summary["choice"] is None:
        print("nenhum ponto da grade respeita a queda máxima de sensibilidade")
    for row in table:
        mark = "*" if row is summary["choice"] else " "
        print(
            f"{mark} p≥{row['min_prob']:.2f}  FP={row['fp_c']:5d} ({row['fp_reduction']:+.0%})  "
            f"Se S={row['sensitivity_s_c']:.3f}  Se V={row['sensitivity_v_c']:.3f}  "
            f"Se S+V={row['sensitivity_sv_c']:.3f}  queda={row['sensitivity_drop_pp']:5.1f} p.p.  "
            f"{'ok' if row['feasible'] else '--'}"
        )


if __name__ == "__main__":
    main()
