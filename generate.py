"""
Text-to-audio generation with a pretrained MMMamba flow-matching model.

Modes:
  single      One prompt, arbitrary duration, denoised in a single pass.
  continuous  One 10 s segment per prompt; each segment is conditioned on the
              tail of the previous one, then segments are concatenated.
  chunked     One prompt, generated chunk by chunk with SSM state passing.
  stream      Prompt schedule over uniform chunks with SSM state passing.
  stream_dyn  Prompt schedule where each schedule entry is one chunk.

Usage:
  python generate.py single --prompt "birds chirping" --duration 30 \
      --pre_trained_path model.pth --null_emb_path null_emb.pth -o output.wav

  python generate.py continuous --prompts "rain falling" "thunder" "birds after storm" \
      --pre_trained_path model.pth --null_emb_path null_emb.pth -o output.wav

  python generate.py chunked --prompt "a dog barking" --duration 20 --chunk_size 64 \
      --pre_trained_path model.pth --null_emb_path null_emb.pth -o output.wav

  python generate.py stream --schedule "0,rain falling" "3,thunder" "6,birds after storm" \
      --duration 10 --chunk_size 64 --history_ratio 0.5 \
      --pre_trained_path model.pth --null_emb_path null_emb.pth -o output.wav

  python generate.py stream_dyn --schedule "0,rain falling" "5,thunder" --duration 10 \
      --pre_trained_path model.pth --null_emb_path null_emb.pth -o output.wav

Schedule entries are "<start_sec>,<prompt>". An empty prompt (e.g. "5,") means
unconditional generation for that segment.

The Stable Audio Open VAE and T5 encoder are gated on Hugging Face: accept the
license at https://huggingface.co/stabilityai/stable-audio-open-1.0 and log in
with `huggingface-cli login` (or set HF_TOKEN) before running.
"""

import argparse
import os

import scipy.io.wavfile as wavfile
import torch
from diffusers import StableAudioPipeline

from tcmamba import MMMamba

SAMPLE_RATE = 44100
FRAMES_PER_SEC = 21.5        # Stable Audio VAE: 2048 samples per latent frame
SAMPLES_PER_FRAME = 2048
TRAIN_LEN = 215              # training length in latent frames (~10 s)
LATENT_DIM = 64
DEVICE = "cuda"


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_pipe():
    pipe = StableAudioPipeline.from_pretrained(
        "stabilityai/stable-audio-open-1.0", torch_dtype=torch.float16)
    return pipe.to(DEVICE)


def load_model(path):
    model = MMMamba().to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.eval()


def load_null_emb(path, dtype):
    null_emb = torch.load(path, map_location=DEVICE, weights_only=True)
    return null_emb.unsqueeze(0).to(dtype=dtype)


def encode_prompts(pipe, prompts, null_emb):
    """Map each unique prompt to its T5 embedding; empty prompt -> null embedding."""
    cache = {}
    for p in dict.fromkeys(prompts):
        cache[p] = (pipe.encode_prompt(p, device=DEVICE, do_classifier_free_guidance=False)
                    if p else null_emb)
    return cache


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def boundary_guidance(v_state, v_cond, history_ratio, eps=1e-12):
    """Guidance direction at a prompt switch.

    v_state = f(null, prev_state) - f(null): what the carried SSM state alone pushes toward.
    v_cond  = f(prompt, prev_state) - f(null): standard CFG direction.

    Keeps ``history_ratio * v_state`` and removes from the remaining prompt
    direction any component that is anti-aligned with the history, so the
    new prompt takes over without being cancelled by the past.
    """
    v1 = history_ratio * v_state
    v2 = v_cond - v1
    v1_f, v2_f = v1.flatten().float(), v2.flatten().float()
    coeff = (torch.dot(v2_f, v1_f) / (torch.dot(v1_f, v1_f) + eps)).to(v1.dtype)
    return v1 + v2 - coeff.clamp(min=0.0) * v1


@torch.no_grad()
def sample_chunk(model, x, cond, null_emb, cfg_scale, num_steps, dtype,
                 time_positions=None, prev_states=None, is_boundary=False, prefix=None,
                 history_ratio=0.5):
    """Euler ODE integration of one chunk from noise (t=0) to data (t=1) with CFG.

    prev_states: {step: per-layer SSM states} from the previous chunk, or None.
    is_boundary: the prompt changed at this chunk; use ``boundary_guidance``.
    history_ratio: share of the carried-state direction kept at a prompt switch.
    prefix:      (noise, clean) latent frames that are inpainted at every step
                 onto the head of ``x`` along the flow path (1-t)*noise + t*clean.
    Returns the final latent (including the prefix) and {step: new SSM states}.
    """
    time_grid = torch.linspace(0, 1, num_steps + 1, device=DEVICE)
    uncond = null_emb.expand_as(cond)
    new_states = {}

    for i in range(num_steps):
        t_val = time_grid[i]
        dt = (time_grid[i + 1] - t_val).item()
        t = t_val.unsqueeze(0)
        state = prev_states.get(i) if prev_states else None

        if prefix is not None:
            noise, clean = prefix
            tv = t_val.item()
            x[:, :, :noise.shape[-1]] = (1 - tv) * noise + tv * clean

        v_cond, s = model(x, t, cond, time_positions=time_positions,
                          block_states=state, return_states=True)
        v_uncond = model(x, t, uncond, time_positions=time_positions)
        guidance = v_cond - v_uncond

        if is_boundary and state is not None:
            v_state = model(x, t, uncond, time_positions=time_positions, block_states=state)
            guidance = boundary_guidance(v_state - v_uncond, guidance, history_ratio)

        new_states[i] = [si.detach().to(dtype=dtype) for si in s]
        x = x + dt * (v_uncond + cfg_scale * guidance)

    return x, new_states


@torch.no_grad()
def generate_stream(model, pipe, chunk_specs, num_frames, null_emb, cfg_scale,
                    num_steps, dtype, conv_warmup=3, history_ratio=0.5):
    """Chunk-by-chunk generation with SSM state passing.

    chunk_specs: list of (start_frame, end_frame, prompt) covering [0, num_frames).
    Every chunk sees its slice of one global noise tensor and of a global
    linspace(0, 1, num_frames) time-position grid. Non-first chunks are
    prepended with ``conv_warmup`` frames from the previous chunk's output so
    the Mamba conv1d has real left context.
    """
    with torch.autocast(DEVICE, dtype=dtype):
        embeds = encode_prompts(pipe, [p for _, _, p in chunk_specs], null_emb)
        noise = torch.randn(1, LATENT_DIM, num_frames, device=DEVICE, dtype=dtype)
        positions = torch.linspace(0, 1, num_frames, device=DEVICE)

        W = conv_warmup
        states, prev_tail, chunks = None, None, []
        for c, (start, end, prompt) in enumerate(chunk_specs):
            use_warmup = c >= 1 and W > 0 and prev_tail is not None and start - W >= 0
            lo = start - W if use_warmup else start
            x = noise[:, :, lo:end].clone()
            prefix = (noise[:, :, lo:start], prev_tail) if use_warmup else None

            x, states = sample_chunk(
                model, x, embeds[prompt], null_emb, cfg_scale, num_steps, dtype,
                time_positions=positions[lo:end], prev_states=states,
                is_boundary=c >= 1 and prompt != chunk_specs[c - 1][2], prefix=prefix,
                history_ratio=history_ratio)

            x = x[:, :, start - lo:]
            chunks.append(x)
            if W > 0 and x.shape[-1] >= W:
                prev_tail = x[:, :, -W:]
            print(f"  chunk {c + 1}/{len(chunk_specs)} "
                  f"[{start / FRAMES_PER_SEC:.1f}s-{end / FRAMES_PER_SEC:.1f}s] '{prompt}'")

    return torch.cat(chunks, dim=-1)


@torch.no_grad()
def generate_continuous(model, pipe, prompts, null_emb, cfg_scale, num_steps, dtype,
                        overlap=32):
    """One TRAIN_LEN segment per prompt. Segment i>0 inpaints the last ``overlap``
    frames of segment i-1 as its prefix; the prefix is dropped before concatenation.
    Returns a list of latent segments to be decoded separately."""
    segments = []
    with torch.autocast(DEVICE, dtype=dtype):
        embeds = encode_prompts(pipe, prompts, null_emb)
        for i, prompt in enumerate(prompts):
            if i == 0:
                x = torch.randn(1, LATENT_DIM, TRAIN_LEN, device=DEVICE, dtype=dtype)
                prefix = None
            else:
                clean = segments[-1][:, :, -overlap:]
                ctx_noise = torch.randn_like(clean)
                x = torch.cat([ctx_noise, torch.randn(1, LATENT_DIM, TRAIN_LEN - overlap,
                                                      device=DEVICE, dtype=dtype)], dim=-1)
                prefix = (ctx_noise, clean)
            x, _ = sample_chunk(model, x, embeds[prompt], null_emb, cfg_scale,
                                num_steps, dtype, prefix=prefix)
            segments.append(x)
            print(f"  segment {i + 1}/{len(prompts)} '{prompt}'")
    return [seg if i == 0 else seg[:, :, overlap:] for i, seg in enumerate(segments)]


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------

def parse_schedule(items):
    """["0,rain", "3.5,thunder"] -> sorted [(start_frame, prompt), ...]."""
    entries = []
    for item in items:
        sec, prompt = item.split(",", 1)
        entries.append((round(float(sec) * FRAMES_PER_SEC), prompt))
    return sorted(entries, key=lambda e: e[0])


def uniform_chunks(entries, num_frames, chunk_size):
    """Fixed-size chunks; each takes the latest prompt starting at or before it."""
    specs = []
    for start in range(0, num_frames, chunk_size):
        prompt = entries[0][1]
        for frame, p in entries:
            if frame <= start:
                prompt = p
        specs.append((start, min(start + chunk_size, num_frames), prompt))
    return specs


def schedule_chunks(entries, num_frames):
    """One chunk per schedule entry; unconditional before the first entry."""
    if entries[0][0] > 0:
        entries = [(0, "")] + entries
    bounds = [f for f, _ in entries[1:]] + [num_frames]
    return [(s, e, p) for (s, p), e in zip(entries, bounds) if e > s]


# ---------------------------------------------------------------------------
# Decoding
# ---------------------------------------------------------------------------

@torch.no_grad()
def vae_decode(pipe, latent, chunk_frames=TRAIN_LEN, overlap_frames=16):
    """Decode a latent to audio in overlapping windows (linear crossfade) to bound VRAM."""
    latent = latent.to(dtype=pipe.vae.dtype)
    total = latent.shape[-1]
    if total <= chunk_frames:
        return pipe.vae.decode(latent).sample.cpu()

    ov = overlap_frames * SAMPLES_PER_FRAME
    fade = torch.linspace(1, 0, ov).view(1, 1, -1)
    parts = []
    for start in range(0, total, chunk_frames - overlap_frames):
        audio = pipe.vae.decode(latent[:, :, start:start + chunk_frames]).sample.cpu()
        if parts:
            prev = parts.pop()
            parts += [prev[:, :, :-ov],
                      fade * prev[:, :, -ov:] + (1 - fade) * audio[:, :, :ov],
                      audio[:, :, ov:]]
        else:
            parts.append(audio)
        if start + chunk_frames >= total:
            break
    return torch.cat(parts, dim=-1)


def save_wav(audio, path):
    audio = audio[0, 0].float().numpy()  # batch 0, first channel -> mono
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    wavfile.write(path, SAMPLE_RATE, audio)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

HISTORY_RATIO_HELP = ("share of the previous audio's momentum kept when the prompt "
                      "switches (0: follow the new prompt only, 1: keep it fully)")


def build_parser():
    parser = argparse.ArgumentParser(description="MMMamba text-to-audio generation")
    sub = parser.add_subparsers(dest="mode", required=True)

    def add(name, help):
        p = sub.add_parser(name, help=help)
        p.add_argument("--pre_trained_path", required=True, help="Model checkpoint (.pth)")
        p.add_argument("--null_emb_path", required=True, help="Learned null text embedding (.pth)")
        p.add_argument("-o", "--output", default="./output.wav")
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--cfg_scale", type=float, default=3.5)
        p.add_argument("--num_steps", type=int, default=20, help="Euler ODE steps")
        p.add_argument("--dtype", default="fp16", choices=["fp16", "bf16"])
        return p

    p = add("single", "single prompt, arbitrary duration")
    p.add_argument("--prompt", required=True)
    p.add_argument("--duration", type=float, default=10.0, help="seconds")

    p = add("continuous", "one 10 s segment per prompt")
    p.add_argument("--prompts", nargs="+", required=True)
    p.add_argument("--overlap", type=int, default=32, help="context frames between segments")

    p = add("chunked", "single prompt, chunked with SSM state passing")
    p.add_argument("--prompt", required=True)
    p.add_argument("--duration", type=float, default=10.0, help="seconds")
    p.add_argument("--chunk_size", type=int, default=64, help="latent frames per chunk")
    p.add_argument("--conv_warmup", type=int, default=3, help="warmup frames per chunk (0 disables)")

    p = add("stream", "prompt schedule over uniform chunks")
    p.add_argument("--schedule", nargs="+", required=True, help='"<start_sec>,<prompt>" entries')
    p.add_argument("--duration", type=float, required=True, help="seconds")
    p.add_argument("--chunk_size", type=int, default=64, help="latent frames per chunk")
    p.add_argument("--conv_warmup", type=int, default=3, help="warmup frames per chunk (0 disables)")
    p.add_argument("--history_ratio", type=float, default=0.5, help=HISTORY_RATIO_HELP)

    p = add("stream_dyn", "prompt schedule, one chunk per entry")
    p.add_argument("--schedule", nargs="+", required=True, help='"<start_sec>,<prompt>" entries')
    p.add_argument("--duration", type=float, required=True, help="seconds")
    p.add_argument("--conv_warmup", type=int, default=3, help="warmup frames per chunk (0 disables)")
    p.add_argument("--history_ratio", type=float, default=0.5, help=HISTORY_RATIO_HELP)
    return parser


def main():
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16

    pipe = load_pipe()
    model = load_model(args.pre_trained_path)
    null_emb = load_null_emb(args.null_emb_path, dtype)
    sampling = dict(null_emb=null_emb, cfg_scale=args.cfg_scale,
                    num_steps=args.num_steps, dtype=dtype)

    if args.mode == "continuous":
        latents = generate_continuous(model, pipe, args.prompts, overlap=args.overlap, **sampling)
    else:
        num_frames = round(args.duration * FRAMES_PER_SEC)
        if args.mode == "single":
            specs = [(0, num_frames, args.prompt)]
        elif args.mode == "chunked":
            specs = uniform_chunks([(0, args.prompt)], num_frames, args.chunk_size)
        elif args.mode == "stream":
            specs = uniform_chunks(parse_schedule(args.schedule), num_frames, args.chunk_size)
        else:
            specs = schedule_chunks(parse_schedule(args.schedule), num_frames)
        latents = [generate_stream(model, pipe, specs, num_frames,
                                   conv_warmup=getattr(args, "conv_warmup", 0),
                                   history_ratio=getattr(args, "history_ratio", 0.5), **sampling)]

    del model
    torch.cuda.empty_cache()
    audio = torch.cat([vae_decode(pipe, z) for z in latents], dim=-1)
    save_wav(audio, args.output)
    print(f"Saved {audio.shape[-1] / SAMPLE_RATE:.1f}s of audio to {args.output}")


if __name__ == "__main__":
    main()
