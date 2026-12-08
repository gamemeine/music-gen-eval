import json
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from music_gen_eval.logger import get_logger

from .features import POOLINGS
from .utils import DEFAULT_LAYER, MOS_LIST, OUTPUT_DIR, add_layer_options, feature_parser, layer_dir, read_scored_split

logger = get_logger(__name__)


def load_features(rows, feature_dir, pooling):
    features = []
    for row in rows:
        with np.load(feature_dir / f"{row['clip_id']}.npz", allow_pickle=False) as data:
            features.append(data[pooling])
    return np.stack(features).astype(np.float64)


def fit_ridge(inputs, scores, alpha):
    center = inputs.mean(axis=0)
    scale = inputs.std(axis=0)
    scale[scale == 0] = 1
    inputs = (inputs - center) / scale
    intercept = scores.mean()

    # Solve in sample space, which is smaller than the feature space on MusicEval.
    gram = inputs @ inputs.T
    gram.flat[:: len(inputs) + 1] += alpha
    weights = inputs.T @ solve(gram, scores - intercept, assume_a="pos")
    return {"weights": weights, "intercept": intercept, "center": center, "scale": scale}


def predict(inputs, model):
    standardized = (inputs - model["center"]) / model["scale"]
    return np.clip(standardized @ model["weights"] + model["intercept"], 1, 5)


def train(rows, val_rows, feature_dir, checkpoint, layers, pooling="mean", alpha=100.0, target="musical"):
    if not rows or not layers or alpha <= 0 or not np.isfinite(alpha):
        raise ValueError("Training requires clips, at least one layer, and a finite positive ridge penalty.")
    if len(layers) > 1 and not val_rows:
        raise ValueError("Layer selection requires clips in the validation split.")

    scores = np.array([row["score"] for row in rows])
    val_scores = np.array([row["score"] for row in val_rows])
    feature_settings = json.loads((feature_dir / "config.json").read_text())
    val_mse = {}
    best_layer = layers[0]
    best_model = None

    for layer in layers:
        directory = layer_dir(feature_dir, layer)
        model = fit_ridge(load_features(rows, directory, pooling), scores, alpha)
        if val_rows:
            predictions = predict(load_features(val_rows, directory, pooling), model)
            val_mse[layer] = float(np.mean((predictions - val_scores) ** 2))
            logger.info("Layer %2d validation MSE = %.6f", layer, val_mse[layer])
            if best_model is not None and val_mse[layer] >= val_mse[best_layer]:
                continue
        best_layer, best_model = layer, model

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        checkpoint,
        **best_model,
        layer=best_layer,
        pooling=pooling,
        alpha=alpha,
        target=target,
        feature_settings=json.dumps(feature_settings),
        validation_mse=json.dumps(val_mse),
    )
    return best_layer


def main():
    parser = feature_parser("Fit a ridge MOS predictor on pooled ACE-Step DiT activations.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to outputs/ace_step15/<pooling>.")
    parser.add_argument("--pooling", choices=POOLINGS, default="mean")
    add_layer_options(parser)
    parser.add_argument("--alpha", type=float, default=100.0, help="Ridge regularization strength.")
    parser.add_argument(
        "--target",
        choices=("musical", "score"),
        default="musical",
        help="Musical Impression MOS or the combined score from the split CSV.",
    )
    parser.add_argument("--mos-list", type=Path, default=MOS_LIST)
    parser.add_argument("--exclude-systems", nargs="*", default=(), metavar="SYSTEM_ID")
    args = parser.parse_args()

    rows = read_scored_split(args.split_dir, "train", args.target, args.mos_list, args.exclude_systems)
    layers = args.layers or (args.layer or DEFAULT_LAYER,)
    val_rows = []
    if len(layers) > 1:
        val_rows = read_scored_split(args.split_dir, "val", args.target, args.mos_list, args.exclude_systems)
    output_dir = args.output_dir or OUTPUT_DIR.with_name(args.pooling)
    checkpoint = output_dir / "model.npz"
    best_layer = train(rows, val_rows, args.feature_dir, checkpoint, layers, args.pooling, args.alpha, args.target)
    logger.info(
        "Trained on %d clips with %s pooling. Saved layer %d to %s", len(rows), args.pooling, best_layer, checkpoint
    )


if __name__ == "__main__":
    main()
