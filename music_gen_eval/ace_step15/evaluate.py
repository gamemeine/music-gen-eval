import json
from pathlib import Path

import numpy as np
import pandas as pd

from music_gen_eval.logger import get_logger
from music_gen_eval.meva.evaluate import metrics, metrics_by_system

from .train import load_features, predict
from .utils import MOS_LIST, OUTPUT_DIR, feature_parser, layer_dir, read_scored_split

logger = get_logger(__name__)


def evaluate(checkpoint, split_dir, feature_dir, split, mos_list, output_dir, systems=()):
    with np.load(checkpoint, allow_pickle=False) as model:
        feature_settings = json.loads((feature_dir / "config.json").read_text())
        if feature_settings != json.loads(str(model["feature_settings"])):
            raise ValueError("The evaluation features use different extraction settings from the checkpoint.")
        target = str(model["target"])
        pooling = str(model["pooling"])
        layer = int(model["layer"])
        validation_mse = json.loads(str(model["validation_mse"]))
        rows = read_scored_split(split_dir, split, target, mos_list)
        if systems:
            rows = [row for row in rows if row["system_id"] in systems]
        if not rows:
            raise ValueError(f"No clips in the {split} split match the selection.")

        inputs = load_features(rows, layer_dir(feature_dir, layer), pooling)
        predictions = predict(inputs, model)

    scores = np.array([row["score"] for row in rows])
    by_system = metrics_by_system(rows, scores, predictions)
    report = {
        "split": split,
        "target": target,
        "layer": layer,
        "pooling": pooling,
        "feature_settings": feature_settings,
        "validation_mse": validation_mse,
        **metrics(scores, predictions),
        "by_system": by_system,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)[["clip_id", "system_id", "score"]]
    results["prediction"] = predictions
    results.to_csv(output_dir / "predictions.csv", index=False)
    pd.DataFrame.from_dict(by_system, orient="index").rename_axis("system_id").to_csv(
        output_dir / "metrics_by_system.csv"
    )
    (output_dir / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    parser = feature_parser("Evaluate an ACE-Step MOS predictor on MusicEval.")
    parser.add_argument("--checkpoint", type=Path, default=OUTPUT_DIR / "model.npz")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--mos-list", type=Path, default=MOS_LIST)
    parser.add_argument("--systems", nargs="*", default=(), metavar="SYSTEM_ID")
    args = parser.parse_args()

    output_dir = args.output_dir or args.checkpoint.parent / args.split
    report = evaluate(
        args.checkpoint,
        args.split_dir,
        args.feature_dir,
        args.split,
        args.mos_list,
        output_dir,
        args.systems,
    )
    logger.info(
        "Evaluation metrics\n%s",
        json.dumps({key: value for key, value in report.items() if key != "by_system"}, indent=2),
    )
    logger.info("Saved results to %s", output_dir)


if __name__ == "__main__":
    main()
