"""
Gujarati text-to-speech with the fine-tuned F5-TTS model.

Install:
    pip install -r requirements.txt

Quick start (downloads the model from Hugging Face on first run):
    python inference.py --text "નમસ્તે, તમે કેમ છો?" --out hello.wav

Your own voice (record 5-10 s of clean Gujarati speech and type exactly what you said):
    python inference.py --text "..." --ref-audio me.wav --ref-text "..." --out out.wav

Long text from a file:
    python inference.py --text-file story.txt --out story.wav
"""

import argparse
import os
import re
import time

# On Apple Silicon, let the few ops MPS lacks fall back to CPU instead of crashing.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import soundfile as sf
from huggingface_hub import hf_hub_download

REPO_ID = "HarshBhanushali7705/F5-TTS-for-Gujarati-Language"
CKPT_NAME = "model_24000_fp16.safetensors"
VOCAB_NAME = "vocab.txt"
REF_AUDIO_NAME = "samples/ref_gu.wav"
REF_TEXT_NAME = "samples/ref_gu.txt"
VOICES_NAME = "voices/voices.json"  # named voice presets: {"priya": {"file", "text", "gender", "style"}, ...}

# The model was fine-tuned from the original (2024) F5-TTS base, not v1.
# Loading it with the v1 config would load without error but sound wrong.
MODEL_CONFIG = "F5TTS_Base"

# Defaults chosen by listening tests; change DEFAULT_SEED to the seed that sounds best.
DEFAULT_SEED = 42  # chosen by ASR-CER tuning; -1 = random
DEFAULT_NFE = 32


def fetch(name, local_dir=None):
    if local_dir and os.path.exists(os.path.join(local_dir, name)):
        return os.path.join(local_dir, name)
    return hf_hub_download(repo_id=REPO_ID, filename=name)


def load_voices(local_dir=None):
    """Named voice presets, or {} if this release has none."""
    import json

    try:
        return json.load(open(fetch(VOICES_NAME, local_dir), encoding="utf-8"))
    except Exception:
        return {}


def resolve_voice(name, local_dir=None):
    """(reference wav path, transcript) for a named voice."""
    voices = load_voices(local_dir)
    key = name.lower()
    if key not in voices:
        raise SystemExit(f"Unknown voice '{name}'. Available: {', '.join(sorted(voices)) or 'none'}")
    v = voices[key]
    return fetch(v["file"], local_dir), v["text"]


def clean_text(text):
    text = text.replace("\u200d", "")  # ZWJ is not in the vocab; ZWNJ (\u200c) is, so keep it
    text = re.sub(r"\s+", " ", text).strip()
    text = text.replace("।", ".")  # danda -> full stop helps chunking
    return text


def use_soundfile_for_audio_loading():
    """New torchaudio releases need the separate torchcodec package just to read a wav.
    F5-TTS only calls torchaudio.load() for the reference clip, so read it with soundfile."""
    import soundfile
    import torch
    import torchaudio

    def _load(path, *args, **kwargs):
        data, sr = soundfile.read(path, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), sr

    torchaudio.load = _load


def detect_weights(ckpt):
    """'ema' if the file holds EMA weights (keys start with 'ema_model.'), else 'raw'."""
    if ckpt.endswith(".safetensors"):
        from safetensors import safe_open

        with safe_open(ckpt, framework="pt") as f:
            keys = list(f.keys())
        return "ema" if any(k.startswith("ema_model.") for k in keys) else "raw"
    return "ema"  # full .pt training checkpoints hold both; F5-TTS defaults to EMA


def load_tts(ckpt, vocab, device=None, weights="auto", vocoder_dir=None, precision="auto"):
    use_soundfile_for_audio_loading()
    from f5_tts.api import F5TTS

    if weights == "auto":
        weights = detect_weights(ckpt)
    use_ema = weights == "ema"
    print(f"Loading {os.path.basename(ckpt)}")
    voc = {}
    try:  # current f5-tts releases
        if vocoder_dir:
            voc = {"vocoder_local_path": vocoder_dir}
        tts = F5TTS(model=MODEL_CONFIG, ckpt_file=ckpt, vocab_file=vocab, use_ema=use_ema, device=device, **voc)
        return set_precision(tts, precision)
    except TypeError:  # older 2024 releases used model_type="F5-TTS"
        if vocoder_dir:
            voc = {"local_path": vocoder_dir}
        tts = F5TTS(model_type="F5-TTS", ckpt_file=ckpt, vocab_file=vocab, use_ema=use_ema, device=device, **voc)
    return set_precision(tts, precision)


def set_precision(tts, precision="auto"):
    """F5-TTS uses fp16 on NVIDIA GPUs but fp32 on Apple GPUs. fp16 on MPS is ~3x faster
    (MacBook Air M5: 51 s -> 15 s for a 9.5 s sentence) with the same output level.
    The vocoder stays fp32 (F5-TTS casts the mel back to fp32 before vocoding)."""
    import torch

    dev = str(getattr(tts, "device", ""))
    if precision == "auto":
        precision = "fp16" if dev.startswith(("mps", "cuda")) else "fp32"
    dtype = torch.float16 if precision == "fp16" else torch.float32
    tts.ema_model = tts.ema_model.to(dtype)
    print(f"Precision: {precision} on {dev}")
    return tts


def main():
    p = argparse.ArgumentParser(description="Gujarati TTS (F5-TTS fine-tune)")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", help="Gujarati text to speak")
    src.add_argument("--text-file", help="UTF-8 text file to speak")
    src.add_argument("--list-voices", action="store_true", help="show the named voices and exit")
    p.add_argument("--voice", help="named voice preset, e.g. priya or samarth (see --list-voices)")
    p.add_argument("--out", default="output.wav")
    p.add_argument("--ref-audio", help="reference voice clip, 5-10 s, wav")
    p.add_argument("--ref-text", help="exact transcript of the reference clip")
    p.add_argument("--local-dir", help="folder with the model files, skips download")
    p.add_argument("--ckpt", help="use this checkpoint file instead of the released one")
    p.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto",
                   help="EMA or raw weights; auto-detected for .safetensors")
    p.add_argument("--nfe", type=int, default=DEFAULT_NFE, help="flow steps: 16 = faster, 32-64 = better")
    p.add_argument("--cfg", type=float, default=2.0, help="classifier-free guidance strength")
    p.add_argument("--sway", type=float, default=-1.0, help="sway sampling coefficient")
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED, help="fixed seed for repeatable output; -1 = random")
    p.add_argument("--device", default=None, help="cuda, mps or cpu (auto by default)")
    p.add_argument("--precision", choices=["auto", "fp16", "fp32"], default="auto",
                   help="auto = fp16 on GPU (CUDA/Apple), fp32 on CPU")
    p.add_argument("--vocoder-dir", help="local folder with Vocos config.yaml + pytorch_model.bin (offline use)")
    p.add_argument("--remove-silence", action="store_true")
    args = p.parse_args()

    if args.list_voices:
        voices = load_voices(args.local_dir)
        if not voices:
            print("This release has no named voices; the default reference voice is used.")
        for name, v in sorted(voices.items()):
            print(f"{name:10s} {v.get('gender', ''):7s} {v.get('style', ''):10s} {v.get('description', '')}")
        return

    text = args.text if args.text else open(args.text_file, encoding="utf-8").read()
    text = clean_text(text)

    ckpt = args.ckpt or fetch(CKPT_NAME, args.local_dir)
    vocab = fetch(VOCAB_NAME, args.local_dir)
    if args.ref_audio:
        if not args.ref_text:
            p.error("--ref-text is required with --ref-audio")
        ref_audio, ref_text = args.ref_audio, args.ref_text
    elif args.voice:
        ref_audio, ref_text = resolve_voice(args.voice, args.local_dir)
    else:
        ref_audio = fetch(REF_AUDIO_NAME, args.local_dir)
        ref_text = open(fetch(REF_TEXT_NAME, args.local_dir), encoding="utf-8").read().strip()

    tts = load_tts(ckpt, vocab, args.device, args.weights, args.vocoder_dir, args.precision)

    t0 = time.time()
    kwargs = dict(
        ref_file=ref_audio,
        ref_text=clean_text(ref_text),
        gen_text=text,
        nfe_step=args.nfe,
        cfg_strength=args.cfg,
        sway_sampling_coef=args.sway,
        speed=args.speed,
        remove_silence=args.remove_silence,
    )
    if args.seed != -1:  # omit for random: old and new f5-tts use different "random" defaults
        kwargs["seed"] = args.seed
    wav, sr, _ = tts.infer(**kwargs)
    elapsed = time.time() - t0
    sf.write(args.out, wav, sr)
    duration = len(wav) / sr
    print(f"Saved {args.out}: {duration:.1f} s audio in {elapsed:.1f} s (RTF {elapsed / duration:.2f}), "
          f"seed {getattr(tts, 'seed', args.seed)}, nfe {args.nfe}")


if __name__ == "__main__":
    main()
