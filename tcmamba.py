"""MMMamba: a time-channel Mamba backbone for flow-matching text-to-audio."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from mamba_ssm import Mamba2
from mamba_ssm.ops.triton.ssd_combined import mamba_split_conv1d_scan_combined


class StatefulMamba2(Mamba2):
    """Mamba2 that exposes ``initial_states`` / ``return_final_states`` on the
    fused-kernel path, so SSM states can be carried across chunks.
    The parameter layout is identical to ``Mamba2``."""

    def forward(self, u, initial_states=None, return_final_states=False):
        A = -torch.exp(self.A_log.float())
        dt_limit_kwargs = (
            {} if self.dt_limit == (0.0, float("inf")) else dict(dt_limit=self.dt_limit)
        )
        out = mamba_split_conv1d_scan_combined(
            self.in_proj(u),
            rearrange(self.conv1d.weight, "d 1 w -> d w"),
            self.conv1d.bias,
            self.dt_bias,
            A,
            D=rearrange(self.D, "(h p) -> h p", p=self.headdim) if self.D_has_hdim else self.D,
            chunk_size=self.chunk_size,
            initial_states=initial_states,
            return_final_states=return_final_states,
            activation=self.activation,
            rmsnorm_weight=self.norm.weight if self.rmsnorm else None,
            rmsnorm_eps=self.norm.eps if self.rmsnorm else 1e-6,
            outproj_weight=self.out_proj.weight,
            outproj_bias=self.out_proj.bias,
            headdim=None if self.D_has_hdim else self.headdim,
            ngroups=self.ngroups,
            norm_before_gate=self.norm_before_gate,
            **dt_limit_kwargs,
        )
        return out  # (output, final_state) if return_final_states else output


class TimestepEmbedding(nn.Module):
    """Sinusoidal embedding of a scalar (flow time or frame position)."""

    def __init__(self, dim, max_period=10000):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
        self.register_buffer("freqs", freqs)

    def forward(self, t):
        args = t[:, None].float() * self.freqs[None, :]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimingEmbedding(nn.Module):
    """Per-frame embedding of the normalized position of each frame in the clip."""

    def __init__(self, dim):
        super().__init__()
        self.sinusoidal = TimestepEmbedding(dim)
        self.proj = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, time_positions):
        B, T = time_positions.shape
        emb = self.proj(self.sinusoidal(time_positions.reshape(-1)))
        return emb.view(B, T, -1)


class ChannelMamba(nn.Module):
    """Mamba2 scanning along the channel axis (in reverse order), applied to
    non-overlapping windows of ``sub_l`` frames."""

    def __init__(self, sub_l, d_state, d_conv, expand):
        super().__init__()
        self.sub_l = sub_l
        self.norm = nn.LayerNorm(sub_l)
        self.mamba = Mamba2(d_model=sub_l, d_state=d_state, d_conv=d_conv,
                            expand=expand, headdim=sub_l // 4)

    def forward(self, x):
        # x: (B, T, D)
        orig_len = x.shape[1]
        x = torch.flip(x, dims=[2])
        pad = (self.sub_l - orig_len % self.sub_l) % self.sub_l
        if pad:
            x = F.pad(x, (0, 0, 0, pad))
        B, L, D = x.shape
        x = x.reshape(B * (L // self.sub_l), self.sub_l, D).permute(0, 2, 1)  # (B*n, D, sub_l)
        out = self.mamba(self.norm(x)).permute(0, 2, 1).reshape(B, L, D)
        return torch.flip(out[:, :orig_len], dims=[2])


class TimeMamba(nn.Module):
    """Mamba2 scanning along the time axis, with optional SSM state passing."""

    def __init__(self, dim, d_state, d_conv, expand):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = StatefulMamba2(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)

    def forward(self, x, initial_states=None, return_final_states=False):
        return self.mamba(self.norm(x), initial_states=initial_states,
                          return_final_states=return_final_states)


class MMMambaBlock(nn.Module):
    """AdaLN -> (time Mamba + channel Mamba) -> text cross-attention -> FFN."""

    def __init__(self, dim, num_heads, d_state, d_conv, expand, sub_l):
        super().__init__()
        self.rmsnorm = nn.RMSNorm(dim)
        self.time_mamba = TimeMamba(dim, d_state, d_conv, expand)
        self.channel_mamba = ChannelMamba(sub_l=sub_l, d_state=d_state, d_conv=d_conv, expand=expand)
        self.norm_cross_attn = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.norm_ffn = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.time_proj = nn.Linear(dim, 2 * dim)

        for layer in (self.ffn[-1], self.cross_attn.out_proj, self.time_proj):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, text_context, t_emb, time_state=None, return_state=False):
        scale, shift = self.time_proj(F.silu(t_emb)).unsqueeze(1).chunk(2, dim=-1)
        h = self.rmsnorm(x) * (1 + scale) + shift

        t_out = self.time_mamba(h, initial_states=time_state, return_final_states=return_state)
        if return_state:
            t_out, new_state = t_out
        h = h + t_out + self.channel_mamba(h)

        attn_out, _ = self.cross_attn(query=self.norm_cross_attn(h), key=text_context, value=text_context)
        h = h + attn_out
        h = h + self.ffn(self.norm_ffn(h))

        if return_state:
            return x + h, new_state
        return x + h


class MMMamba(nn.Module):
    """Velocity network over VAE latents of shape (B, latent_channels, T)."""

    def __init__(self, text_emb_dim=768, latent_channels=64, num_layers=48, model_dim=768,
                 num_heads=16, d_state=128, d_conv=4, expand=2, sub_l=64):
        super().__init__()
        self.in_proj = nn.Linear(latent_channels, model_dim)
        self.norm_out = nn.LayerNorm(model_dim)
        self.output_proj = nn.Linear(model_dim, latent_channels)
        self.text_proj = nn.Linear(text_emb_dim, model_dim)
        self.time_embed = nn.Sequential(
            TimestepEmbedding(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.SiLU(),
            nn.Linear(model_dim, model_dim),
        )
        self.timing_embed = TimingEmbedding(model_dim)
        self.mamba_blocks = nn.ModuleList([
            MMMambaBlock(model_dim, num_heads, d_state, d_conv, expand, sub_l)
            for _ in range(num_layers)
        ])

    def forward(self, x, timestep, text_embeddings, time_positions=None,
                block_states=None, return_states=False):
        """
        x:               (B, latent_channels, T) noisy latent
        timestep:        (B,) flow time in [0, 1]
        text_embeddings: (B, L, text_emb_dim)
        time_positions:  (T,) or (B, T) normalized frame positions; defaults to linspace(0, 1, T)
        block_states:    list of per-layer TimeMamba SSM states from a previous chunk
        return_states:   also return the final per-layer SSM states
        """
        x = self.in_proj(x.transpose(1, 2))  # (B, T, D)
        B, T, _ = x.shape
        if time_positions is None:
            time_positions = torch.linspace(0, 1, T, device=x.device)
        if time_positions.dim() == 1:
            time_positions = time_positions.unsqueeze(0)
        x = x + self.timing_embed(time_positions.expand(B, -1))

        text_tokens = self.text_proj(text_embeddings)
        t_emb = self.time_embed(timestep)

        new_states = []
        for i, block in enumerate(self.mamba_blocks):
            state = block_states[i] if block_states is not None else None
            if return_states:
                x, s = block(x, text_tokens, t_emb, time_state=state, return_state=True)
                new_states.append(s)
            else:
                x = block(x, text_tokens, t_emb, time_state=state)

        x = self.output_proj(self.norm_out(x)).transpose(1, 2)
        return (x, new_states) if return_states else x
