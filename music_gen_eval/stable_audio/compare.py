"""Compare frozen MusicEval CNNs on Base/Small signals, on MusicEval or SongEval."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

from music_gen_eval.meva.evaluate import metrics
from music_gen_eval.meva.nets import LossCurveCNN
from music_gen_eval.meva.train import predict, read_split
from music_gen_eval.utils import select_device

from .extract import MODELS, extract
from .run import load_dataset

ROOT = Path("outputs/stable_audio")
SONGEVAL = Path("data/SongEval")
SONGEVAL_REV = "add0f9192de1f6211e0fce65211e54799de9392b"


def musiceval_rows():
    root = Path("data/MusicEval-full")
    rows = read_split(Path("data/splits/musiceval"), "test")
    ratings = pd.read_csv(root / "sets/test_mos_list.txt", names=["file", "quality", "alignment"]).set_index("file")
    prompts, overrides = [
        pd.read_csv(root / name, sep="\t").set_index("id").text.to_dict()
        for name in ("prompt_info.txt", "demo_prompt_info.txt")
    ]
    for row in rows:
        name = row["clip_id"] + ".wav"
        row["musicality"] = ratings.at[name, "quality"]
        row["group"] = overrides[name] if name in overrides else prompts[row["prompt_id"]]
    return rows


def songeval_rows(limit):
    from huggingface_hub import hf_hub_download, snapshot_download

    source = {
        "repo_id": "ASLP-lab/SongEval",
        "repo_type": "dataset",
        "revision": SONGEVAL_REV,
        "local_dir": SONGEVAL,
        "token": False,
    }
    metadata = SONGEVAL / "metadata.jsonl"
    if not metadata.is_file():
        hf_hub_download(filename="metadata.jsonl", **source)
    records = [json.loads(line) for line in metadata.read_text(encoding="utf-8").splitlines()]
    if limit is not None:
        records = random.Random(42).sample(records, limit)
    missing = [r["file_name"] for r in records if not (SONGEVAL / r["file_name"]).is_file()]
    if missing:
        snapshot_download(allow_patterns=missing, max_workers=4, **source)
    rows = []
    for record in records:
        path = SONGEVAL / record["file_name"]
        scores = [float(a["Musicality"]) for a in record["annotation"]]
        if not scores or not all(1 <= s <= 5 for s in scores):
            raise ValueError(f"Invalid Musicality ratings for {path}")
        score = float(np.mean(scores))
        rows.append(
            {"clip_id": path.stem, "audio_path": str(path), "score": score, "musicality": score, "group": path.stem}
        )
    return rows


def transfer_interval(frame, target):
    """Paired bootstrap of the change in Spearman for the same frozen Base CNN."""
    groups = list(frame.groupby("group", sort=False).indices.values())
    rng = np.random.default_rng(42)
    y = frame[target].to_numpy()
    base = frame["base_on_base"].to_numpy()
    small = frame["base_on_small"].to_numpy()

    def delta(idx):
        return spearmanr(y[idx], small[idx]).statistic - spearmanr(y[idx], base[idx]).statistic

    draws = []
    for _ in range(1000):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        if all(np.ptp(x[idx]) > 0 for x in (y, base, small)):
            draws.append(delta(idx))
    lo, hi = np.quantile(draws, [0.025, 0.975]) if draws else (None, None)
    observed = delta(slice(None)) if all(np.ptp(x) > 0 for x in (y, base, small)) else None
    return {
        "target": target,
        "delta_spearman": observed,
        "ci95_low": lo,
        "ci95_high": hi,
        "bootstrap_groups": len(groups),
    }


def compare(benchmark, device_name, limit=None, song_systems=None):
    if limit is not None and (benchmark != "songeval" or limit < 2):
        raise ValueError("--limit is for a SongEval pilot of at least two songs")
    rows = musiceval_rows() if benchmark == "musiceval" else songeval_rows(limit)
    frame = pd.DataFrame(rows)
    if song_systems is not None:
        if benchmark != "songeval":
            raise ValueError("--song-systems only applies to SongEval")
        systems = pd.read_csv(song_systems, dtype=str).set_index("clip_id", verify_integrity=True).system_id
        frame["system_id"] = frame.clip_id.map(systems).str.strip()
        if frame.system_id.isna().any() or frame.system_id.isin(["", "ALL"]).any():
            raise ValueError("Provide a generator ID for every selected SongEval clip")
    device = select_device(device_name)
    output = ROOT / "comparison" / (f"songeval-pilot-{limit}" if limit else benchmark)
    targets = ["score", "musicality"] if benchmark == "musiceval" else ["musicality"]
    # Match the target precision used by the original evaluator, including ties.
    frame[targets] = frame[targets].astype(np.float32).astype(float)
    groups = frame.groupby("system_id").indices if "system_id" in frame else {}
    reports = []
    for signals in MODELS:
        feature_dir = (ROOT if benchmark == "musiceval" else ROOT / "songeval") / signals / "features"
        extract(rows, feature_dir, device_name, signals)
        ds = load_dataset(rows, feature_dir)
        for cnn in MODELS:
            checkpoint = torch.load(ROOT / f"{cnn}-loss/best.pt", map_location="cpu", weights_only=True)
            model = LossCurveCNN(ds.tensors[0].shape[1], 1500).to(device)
            model.load_state_dict(checkpoint["model_state"])
            _, p = predict(model, DataLoader(ds, batch_size=64), device)
            if not np.isfinite(p).all():
                raise ValueError(f"Nonfinite prediction for {cnn} on {signals}")
            frame[f"{cnn}_on_{signals}"] = p
            for target in targets:
                y = frame[target].to_numpy()
                for system, idx in [("ALL", slice(None)), *sorted(groups.items())]:
                    reports.append(
                        dict(cnn=cnn, signals=signals, target=target, system_id=system, **metrics(y[idx], p[idx]))
                    )
    output.mkdir(parents=True, exist_ok=True)
    frame.drop(columns=["audio_path", "group"]).to_csv(output / "predictions.csv", index=False)
    scores = pd.DataFrame(reports)
    scores.to_csv(output / "metrics.csv", index=False)
    intervals = pd.DataFrame([transfer_interval(frame, t) for t in targets])
    intervals.to_csv(output / "transfer.csv", index=False)
    print(scores[scores.system_id == "ALL"].round(4).to_string(index=False))
    print(intervals.round(4).to_string(index=False))
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["musiceval", "songeval"])
    parser.add_argument("--device", default="auto", choices=["cpu", "cuda", "auto"])
    parser.add_argument("--limit", type=int, help="Random SongEval pilot (fixed seed), written separately")
    parser.add_argument("--song-systems", type=Path, help="Optional verified SongEval mapping CSV: clip_id,system_id")
    args = parser.parse_args()
    compare(args.benchmark, args.device, args.limit, args.song_systems)
