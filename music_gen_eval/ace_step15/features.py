import hashlib
import json
import math
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from tqdm import tqdm

from music_gen_eval.logger import get_logger
from music_gen_eval.meva.train import read_split
from music_gen_eval.utils import select_device

from .utils import DEFAULT_LAYER, NUM_LAYERS, add_layer_options, feature_parser, layer_dir, rescale_clip

MODEL_ID = "Runware/acestep-v15-turbo-diffusers"
POOLINGS = ("mean", "max", "mean-std")
logger = get_logger(__name__)


class LayersCollected(Exception):
    pass


@torch.inference_mode()
def encode_blank_condition(pipe, device):
    text, text_mask, lyrics, lyrics_mask = pipe.encode_prompt(prompt="", lyrics="", device=device, audio_duration=30.0)
    reference = pipe.condition_encoder.silence_latent[:, : math.ceil(30 * pipe.latents_per_second)]
    states, _ = pipe.condition_encoder(
        text_hidden_states=text,
        text_attention_mask=text_mask,
        lyric_hidden_states=lyrics,
        lyric_attention_mask=lyrics_mask,
        refer_audio_acoustic_hidden_states_packed=reference,
        refer_audio_order_mask=torch.zeros(1, device=device, dtype=torch.long),
    )
    return states


@torch.inference_mode()
def extract_dit_hidden_states(pipe, waveform, condition, layers, timestep, seed):
    device = condition.device
    dtype = pipe.transformer.dtype
    hop = math.prod(pipe.vae.config.downsampling_ratios)
    waveform = F.pad(waveform, (0, -waveform.shape[-1] % hop))
    waveform = waveform.unsqueeze(0).to(device=device, dtype=pipe.vae.dtype)
    clean = pipe.vae.encode(waveform).latent_dist.mode().transpose(1, 2).float()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(seed)).to(device)
    noisy = clean.lerp(noise, timestep).to(dtype)

    silence, _ = pipe.prepare_src_latents(device=device, dtype=dtype, latent_length=clean.shape[1])
    context = torch.cat((silence, torch.ones_like(silence)), dim=-1)
    t = torch.full((1,), timestep, device=device, dtype=dtype)

    pooled = {}
    last_layer = max(layers)

    def collect(layer, module, inputs, output):
        pooled[layer] = pool_hidden_states(output[0].float().cpu())
        if layer == last_layer:
            raise LayersCollected

    hooks = [pipe.transformer.layers[layer - 1].register_forward_hook(partial(collect, layer)) for layer in layers]
    try:
        pipe.transformer(
            hidden_states=noisy,
            timestep=t,
            timestep_r=t,
            encoder_hidden_states=condition,
            context_latents=context,
        )
    except LayersCollected:
        pass
    finally:
        for hook in hooks:
            hook.remove()
    return pooled


def pool_hidden_states(states):
    mean = states.mean(dim=0)
    return {
        "mean": mean.numpy(),
        "max": states.amax(dim=0).numpy(),
        "mean-std": torch.cat((mean, states.std(dim=0, correction=0))).numpy(),
    }


def extract(
    rows,
    feature_dir,
    layers=(DEFAULT_LAYER,),
    timestep=0.5,
    seed=42,
    device_name="auto",
    local_files_only=False,
    max_seconds=None,
):
    if not layers or any(not 1 <= layer <= NUM_LAYERS for layer in layers) or not 0 < timestep < 1:
        raise ValueError(f"Use DiT layers from 1 to {NUM_LAYERS} and a timestep between 0 and 1.")
    if max_seconds is not None and (not math.isfinite(max_seconds) or max_seconds <= 0):
        raise ValueError("--max-seconds must be a finite positive number.")

    device = select_device(device_name)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    feature_dir.mkdir(parents=True, exist_ok=True)
    settings = {"model_id": MODEL_ID, "timestep": timestep, "seed": seed, "dtype": str(dtype)}
    if max_seconds is not None:
        settings["max_seconds"] = max_seconds
    config_path = feature_dir / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != settings:
            raise ValueError(f"Different extraction settings in {config_path}. Choose a different --feature-dir.")
    else:
        config_path.write_text(json.dumps(settings, indent=2))

    for layer in layers:
        layer_dir(feature_dir, layer).mkdir(exist_ok=True)

    pending = []
    for row in rows:
        paths = {layer: layer_dir(feature_dir, layer) / f"{row['clip_id']}.npz" for layer in layers}
        missing = {layer: path for layer, path in paths.items() if not path.exists()}
        if missing:
            pending.append((row, missing))
    if not pending:
        logger.info("Reusing cached features for %d clips.", len(rows))
        return

    from diffusers import AceStepPipeline

    logger.info("Extracting %d clips on %s, DiT layers %s.", len(pending), device, ", ".join(map(str, layers)))
    pipe = AceStepPipeline.from_pretrained(
        MODEL_ID,
        dtype=dtype,
        local_files_only=local_files_only,
        audio_tokenizer=None,
        audio_token_detokenizer=None,
    )
    pipe.text_encoder.set_attn_implementation("eager")
    pipe.vae.decoder = None
    pipe.to(device)
    pipe.vae.enable_tiling()
    condition = encode_blank_condition(pipe, device)
    pipe.text_encoder = None
    if device.type == "mps":
        torch.mps.empty_cache()
        tile_seconds = pipe.vae.tile_sample_min_length / pipe.sample_rate
        if max_seconds is None or max_seconds > tile_seconds:
            # Defer the few long clips that need much larger MPS allocations.
            pending.sort(key=lambda item: sf.info(item[0]["audio_path"]).duration > tile_seconds)

    for row, paths in tqdm(pending, desc="Extracting DiT hidden states"):
        with sf.SoundFile(row["audio_path"]) as audio:
            rate = audio.samplerate
            frames = max(1, round(max_seconds * rate)) if max_seconds is not None else -1
            samples = audio.read(frames, dtype="float32", always_2d=True)
        waveform = rescale_clip(torch.from_numpy(samples.T.copy()), rate, pipe.sample_rate)
        clip_seed = seed + int(hashlib.sha256(row["clip_id"].encode()).hexdigest()[:8], 16)
        long_mps_clip = device.type == "mps" and waveform.shape[-1] > pipe.vae.tile_sample_min_length
        if long_mps_clip:
            torch.mps.empty_cache()
        pooled = extract_dit_hidden_states(pipe, waveform, condition, paths, timestep, clip_seed)
        if long_mps_clip:
            torch.mps.empty_cache()
        for layer, path in paths.items():
            features = pooled[layer]
            if not all(np.isfinite(values).all() for values in features.values()):
                raise ValueError(f"Nonfinite hidden states for {row['clip_id']} at layer {layer}.")
            with TemporaryDirectory(dir=path.parent) as temp_dir:
                temporary = Path(temp_dir) / path.name
                np.savez_compressed(temporary, **features)
                temporary.replace(path)


def main():
    parser = feature_parser("Extract ACE-Step DiT hidden-state features for MusicEval.")
    parser.add_argument("--splits", nargs="+", choices=("train", "val", "test"), default=("train", "val", "test"))
    add_layer_options(parser)
    parser.add_argument("--timestep", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--max-seconds", type=float, help="Extract only the first N seconds of each clip.")
    args = parser.parse_args()

    rows = [row for split in args.splits for row in read_split(args.split_dir, split)]
    layers = args.layers or (args.layer or DEFAULT_LAYER,)
    extract(
        rows, args.feature_dir, layers, args.timestep, args.seed, args.device, args.local_files_only, args.max_seconds
    )


if __name__ == "__main__":
    main()
