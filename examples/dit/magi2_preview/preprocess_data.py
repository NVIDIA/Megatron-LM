# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Encode real UltraVideo clips into a MAGI-2 Preview cache using released encoders.

Reference: https://github.com/SandAI-org/MAGI-2-preview/tree/
f68a0f9bbccbea56e0177a9bd912abc3b18ffe61. No teacher or generated latents are used.
This is a bounded fine-tuning cache preparation utility, not a reproduction of
SandAI's unpublished training dataset pipeline.
"""

import argparse
import csv
import gc
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

LOGGER = logging.getLogger(__name__)
REFERENCE_REVISION = "f68a0f9bbccbea56e0177a9bd912abc3b18ffe61"
CACHE_PROFILE = "wan22_preview"


def _sha256(path):
    """Hash provenance inputs without retaining their contents in memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path, value):
    """Publish a complete JSON artifact atomically."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _probe(path):
    """Read video/audio stream identities without decoding frames."""
    command = ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)]
    return json.loads(subprocess.check_output(command, text=True))


def _select(args):
    """Keep CSV order and require real audio, captions and the complete requested interval."""
    chosen, skipped = [], []
    with args.captions.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            clip = Path(row["clip_id"]).name
            if clip != row["clip_id"] or not clip.endswith(".mp4"):
                raise ValueError(f"Unsafe source clip identity: {row['clip_id']!r}")
            path = args.videos / clip
            if not path.is_file():
                skipped.append({"clip_id": clip, "reason": "source file absent"})
                continue
            caption = row.get(args.caption_column, "").strip()
            if not caption:
                skipped.append({"clip_id": clip, "reason": "caption empty"})
                continue
            probe = _probe(path)
            kinds = {entry.get("codec_type") for entry in probe["streams"]}
            duration = float(probe.get("format", {}).get("duration", 0))
            if not {"video", "audio"} <= kinds or duration < args.duration:
                skipped.append(
                    {"clip_id": clip, "reason": "missing real A/V or interval too short"}
                )
                continue
            chosen.append(
                {
                    "clip_id": clip.removesuffix(".mp4"),
                    "source": str(path.resolve()),
                    "source_sha256": _sha256(path),
                    "caption": caption,
                    "caption_column": args.caption_column,
                    "stream_probe": probe,
                }
            )
            if len(chosen) == args.max_clips:
                break
    if len(chosen) != args.max_clips:
        raise ValueError(
            f"Found {len(chosen)} valid real clips, need {args.max_clips}; skipped {len(skipped)}"
        )
    return chosen, skipped


def _video(path, *, frames, fps, height, width, device):
    """Decode an aligned center crop with a recorded deterministic ffmpeg transform."""
    filters = (
        f"fps={fps},scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={width}:{height}"
    )
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-an",
        "-vf",
        filters,
        "-frames:v",
        str(frames),
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    pixels = np.frombuffer(subprocess.check_output(command), dtype=np.uint8)
    expected = frames * height * width * 3
    if pixels.size != expected:
        raise ValueError(f"{path}: decoded {pixels.size} values instead of {expected}")
    video = torch.from_numpy(pixels.copy().reshape(frames, height, width, 3))
    return video.permute(3, 0, 1, 2).unsqueeze(0).to(device=device, dtype=torch.float32) / 127.5 - 1


def _audio(path, duration, device):
    """Invert the released decoder's 441/512 time correction before audio encoding.

    The public inference engine resamples decoded 44.1 kHz audio by 441/512.
    Its inverse is inferred here: decode the real waveform at 44.1 kHz, then
    resample its length by 512/441. The encoder itself remains unchanged.
    """
    from scipy.signal import resample

    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-vn",
        "-t",
        str(duration),
        "-ac",
        "2",
        "-ar",
        "44100",
        "-f",
        "f32le",
        "pipe:1",
    ]
    samples = np.frombuffer(subprocess.check_output(command), dtype=np.float32)
    expected = round(duration * 44100)
    if samples.size != expected * 2:
        raise ValueError(f"{path}: audio did not cover the exact requested interval")
    audio = samples.reshape(expected, 2)
    stretched_length = round(duration * 51200)
    if stretched_length % 2048:
        raise ValueError("Requested interval must align to the released audio latent cadence")
    stretched = resample(audio, stretched_length, axis=0).astype(np.float32)
    return torch.from_numpy(stretched.T.copy()).unsqueeze(0).to(device)


def _tensor_file(path, payload):
    """Write a new tensor cache atomically; existing cache entries are never overwritten."""
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _release():
    """Release one encoder before loading the next large model."""
    gc.collect()
    torch.cuda.empty_cache()


def _validate_latents(video, audio, *, frames, height, width):
    """Verify actual codec output instead of assigning geometry by assumption."""
    expected = (48, (frames - 1) // 4 + 1, height // 16, width // 16)
    if tuple(video.shape) != expected:
        raise ValueError(f"{CACHE_PROFILE}: Wan output {tuple(video.shape)} != {expected}")
    if audio.ndim != 3 or audio.shape[0] != 1 or audio.shape[1] == 0 or audio.shape[-1] != 64:
        raise ValueError(f"{CACHE_PROFILE}: audio output must be nonempty [1, L, 64]")
    if not torch.isfinite(video).all() or not torch.isfinite(audio).all():
        raise ValueError(f"{CACHE_PROFILE}: encoder produced non-finite latents")


def run(args):
    """Encode prompts, then real video/audio, recording exact source/codec provenance."""
    for executable in ("ffmpeg", "ffprobe"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Missing required decoder executable: {executable}")
    revision = subprocess.check_output(
        ["git", "-C", str(args.reference_repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if revision != REFERENCE_REVISION:
        raise ValueError(f"Expected pinned reference {REFERENCE_REVISION}, found {revision}")
    if args.output_root.exists() and any(args.output_root.iterdir()):
        raise FileExistsError(f"Refusing nonempty output root: {args.output_root}")
    if not torch.cuda.is_available():
        raise RuntimeError("Encoder execution requires a CUDA device")
    for directory in ("prompt_cache/conditions", "real_latents/latents", "ultravideo_prompts"):
        (args.output_root / directory).mkdir(parents=True, exist_ok=True)
    selected, skipped = _select(args)
    _json(args.output_root / "source_selection.json", {"selected": selected, "skipped": skipped})
    source_files = [
        "inference/model/qwen35.py",
        "inference/model/vae2_2.py",
        "inference/model/sa_audio_vae.py",
        "inference/pipeline/audio_decoder.py",
    ]
    checkpoint_files = {
        str(path.relative_to(args.checkpoints)): path.stat().st_size
        for component in ("text_encoder", "vae", "stable-audio-open-1.0")
        for path in (args.checkpoints / component).rglob("*")
        if path.is_file()
    }
    provenance = {
        "cache_profile": CACHE_PROFILE,
        "reference_revision": revision,
        "reference_repo": str(args.reference_repo.resolve()),
        "reference_source_sha256": {
            name: _sha256(args.reference_repo / name) for name in source_files
        },
        "checkpoint_root": str(args.checkpoints.resolve()),
        "checkpoint_file_bytes": checkpoint_files,
        "caption_csv": str(args.captions.resolve()),
        "caption_csv_sha256": _sha256(args.captions),
        "encoder_input_range": [-1, 1],
        "video_normalization": "official per-channel (posterior_mu - channel_mean) / channel_std",
        "text_encoder_skip_layer": 2,
        "text_encoder_feature": "hidden_states[-3]",
        "audio_time_stretch": 512 / 441,
        "audio_time_stretch_basis": "inverse of public decode_audio 441/512; not a published training recipe",
        "audio_bottleneck": "official sampled VAE posterior, fixed seed per clip",
        "duration_seconds": args.duration,
        "seed": args.seed,
        "spatial_resize": "ffmpeg Lanczos scale-up-to-cover then center crop",
        "frame_sampling": "preview 12.5 fps",
        "training_scope": "real encoded data for flow-matching fine-tuning; no teacher/distillation targets",
    }
    _json(args.output_root / "encoder_provenance.json", provenance)
    sys.path.insert(0, str(args.reference_repo.resolve()))
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from inference.model.qwen35 import Qwen35TextEncoder

    text_encoder = Qwen35TextEncoder(
        str(args.checkpoints / "text_encoder"),
        device="cuda",
        precision=torch.bfloat16,
        max_length=args.max_text_length,
        skip_layer=2,
    )
    for index, item in enumerate(selected):
        embeds = text_encoder.encode(item["caption"]).detach().cpu()
        if (
            embeds.ndim != 3
            or embeds.shape[0] != 1
            or embeds.shape[-1] != 5120
            or not torch.isfinite(embeds).all()
        ):
            raise ValueError("Official text encoder returned invalid features")
        payload = {
            "source_index": index,
            "text_encoder": "qwen3.5-27b",
            "conditioning": {
                "positive": {
                    "prompt_embeds": embeds,
                    "text_token_tags": torch.full((embeds.shape[1],), 2, dtype=torch.long),
                }
            },
            "caption": item["caption"],
            "skip_layer": 2,
            "reference_revision": revision,
        }
        _tensor_file(
            args.output_root / "prompt_cache/conditions" / f"condition_{index:08d}.pt", payload
        )
        LOGGER.info("encoded prompt %d/%d: %d tokens", index + 1, len(selected), embeds.shape[1])
    del text_encoder, embeds, payload
    _release()
    from inference.model.vae2_2 import get_vae2_2
    from inference.pipeline.audio_decoder import SAAudioFeatureExtractor

    video_encoder = get_vae2_2(str(args.checkpoints / "vae/Wan2.2_VAE.pth"), "cuda", torch.float32)
    audio_encoder = SAAudioFeatureExtractor(str(args.checkpoints / "stable-audio-open-1.0"))
    if audio_encoder.sample_rate != 44100 or audio_encoder.downsampling_ratio != 2048:
        raise ValueError("Released Stable Audio codec sample rate/downsampling ratio changed")
    manifests = []
    for index, item in enumerate(selected):
        torch.manual_seed(args.seed + index)
        torch.cuda.manual_seed_all(args.seed + index)
        with torch.inference_mode():
            waveform = _audio(item["source"], args.duration, "cuda")
            audio = audio_encoder.encode(waveform).transpose(1, 2).float().cpu().contiguous()
            if audio.shape[1] != round(args.duration * 25):
                raise ValueError("Audio encoder output does not match the effective 25 Hz cadence")
            pixels = _video(
                item["source"],
                frames=args.preview_frames,
                fps=12.5,
                height=args.preview_height,
                width=args.preview_width,
                device="cuda",
            )
            video = video_encoder.encode(pixels)[0].float().cpu().contiguous()
            _validate_latents(
                video,
                audio,
                frames=args.preview_frames,
                height=args.preview_height,
                width=args.preview_width,
            )
            metadata = {
                "clip_id": item["clip_id"],
                "num_frames": args.preview_frames,
                "fps": 12.5,
                "height": args.preview_height,
                "width": args.preview_width,
                "temporal_stride": 4,
                "cache_profile": CACHE_PROFILE,
                "video_codec": "wan2.2-ti2v-5b",
                "audio_codec": "stable-audio-open-1.0",
                "text_encoder": "qwen3.5-27b",
                "reference_revision": revision,
                "source_sha256": item["source_sha256"],
                "duration_seconds": args.duration,
                "audio_effective_latent_fps": 25.0,
                "audio_time_stretch": 512 / 441,
                "seed": args.seed + index,
                "video_latent_shape": list(video.shape),
                "audio_latent_shape": list(audio.shape),
            }
            payload = {"video_latent": video, "audio_latent": audio, "meta": metadata}
            _tensor_file(
                args.output_root / "real_latents/latents" / f"{item['clip_id']}.pt", payload
            )
            manifests.append(metadata)
            del pixels, video
        LOGGER.info("encoded real clip %d/%d: %s", index + 1, len(selected), item["clip_id"])
    mapping = [
        {"index": index, "clip_ids": [item["clip_id"] + ".mp4"]}
        for index, item in enumerate(selected)
    ]
    (args.output_root / "ultravideo_prompts/ultravideo_index_to_clipid.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in mapping)
    )
    (args.output_root / "real_latents/manifest_rank0.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in manifests)
    )
    _json(
        args.output_root / "completed.json",
        {
            "clips": len(selected),
            "cache_profile": CACHE_PROFILE,
            "output_root": str(args.output_root),
            "reference_revision": revision,
            "all_features_encoded_from_real_media": True,
        },
    )


def main():
    """Run bounded encoding on a GPU with locally downloaded released encoder weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-repo", required=True, type=Path)
    parser.add_argument("--checkpoints", required=True, type=Path)
    parser.add_argument("--videos", required=True, type=Path)
    parser.add_argument("--captions", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--max-clips", type=int, default=8)
    parser.add_argument("--caption-column", default="Summarized Description")
    parser.add_argument("--preview-frames", type=int, default=17)
    parser.add_argument("--preview-height", type=int, default=512)
    parser.add_argument("--preview-width", type=int, default=896)
    parser.add_argument("--max-text-length", type=int, default=7000)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    if (
        args.max_clips < 1
        or args.max_text_length < 1
        or args.preview_frames < 5
        or (args.preview_frames - 1) % 4
    ):
        parser.error("Positive clip/text counts and preview_frames=4*n+1 (n>=1) are required")
    if any(value < 16 or value % 16 for value in (args.preview_height, args.preview_width)):
        parser.error("Canvas dimensions must be positive multiples of sixteen")
    args.duration = (args.preview_frames - 1) / 12.5
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args)


if __name__ == "__main__":
    main()
