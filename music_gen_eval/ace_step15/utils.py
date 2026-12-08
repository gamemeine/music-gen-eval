import argparse
import csv
from pathlib import Path

from torchaudio.functional import resample

from music_gen_eval.meva.train import read_split

SPLIT_DIR = Path("data/splits/musiceval")
FEATURE_DIR = Path("outputs/ace_step15/features")
OUTPUT_DIR = Path("outputs/ace_step15/mean")
MOS_LIST = Path("data/MusicEval-full/sets/total_mos_list.txt")
DEFAULT_LAYER = 12
NUM_LAYERS = 24


def rescale_clip(waveform, sample_rate, target_rate, channels=2):
    if waveform.shape[0] != channels:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != target_rate:
        waveform = resample(waveform, sample_rate, target_rate)
    return waveform.expand(channels, -1).contiguous()


def read_scored_split(split_dir, split, target, mos_list, exclude_systems=()):
    rows = read_split(split_dir, split, exclude_systems)
    if target == "musical":
        with mos_list.open(newline="") as stream:
            scores = {Path(name).stem: float(musical) for name, musical, _ in csv.reader(stream)}
        for row in rows:
            row["score"] = scores[row["clip_id"]]
    return rows


def feature_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--feature-dir", type=Path, default=FEATURE_DIR)
    return parser


def parse_layer_range(value):
    try:
        start, end = map(int, value.split(":"))
        if 1 <= start <= end <= NUM_LAYERS:
            return tuple(range(start, end + 1))
    except ValueError:
        pass
    raise argparse.ArgumentTypeError(f"Use START:END with inclusive bounds from 1 to {NUM_LAYERS}.")


def add_layer_options(parser):
    options = parser.add_mutually_exclusive_group()
    options.add_argument(
        "--layer",
        type=int,
        choices=range(1, NUM_LAYERS + 1),
        metavar="N",
        help=f"DiT block number (1-based, default: {DEFAULT_LAYER}).",
    )
    options.add_argument("--layers", type=parse_layer_range, metavar="START:END", help="Inclusive DiT block range.")


def layer_dir(feature_dir, layer):
    return feature_dir / f"layer-{layer:02d}"
