<div align="center">

<h2>MFlowAudio: Efficient Text-to-Audio Synthesis via Mamba-based Stateful Flow Matching </h2>

[Hao Dai](https://github.com/daihao42), [Panyu Chen](https://ocelottamer.github.io/), [Jagmohan Chauhan](https://sites.google.com/view/jagmohan-chauhan/home)

University College London

King's College London


[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

</div>
<div align="center">
<img src="figs/mflowaudio.pdf" alt="Visualization">
</div>

## Usage

### Installation

```
cd ws
pixi install .
bash install_mamba.sh
```

## Download Checkpoints

```
hf download mflowaudio/MFlowAudio
```

## Sampling

Text-to-audio generation with a pretrained MMMamba flow-matching model.


```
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

```

Schedule entries are "<start_sec>,<prompt>". An empty prompt (e.g. "5,") means
unconditional generation for that segment.


## Citation

If you find our work useful, please cite our related paper:

```
# NeurIPS 2026
@inproceedings{
dai2026mflowaudio,
title={{MF}lowAudio: Efficient Text-to-Audio Synthesis via Mamba-based Stateful Flow Matching},
author={Hao Dai and Panyu Chen and Jagmohan Chauhan},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={https://openreview.net/forum?id=TZhAYHK2IA}
}

```

