#!/usr/bin/env python3
"""Tiny CPU ablation lab for PrimePhase attention mechanics.

This is deliberately adjacent to, not a mutation of, the canonical PrimePhase model.
It preserves the structural ingredients we care about while shrinking to roughly
100k parameters so multiple treatments can be trained quickly on CPU.

Questions isolated here:

* unit-circle observation ``(sin θ, cos θ)`` versus zero-referenced chord
  observation ``(sin θ, cos θ - 1)``;
* optional RMS rescaling of the zero-referenced observation;
* one broadcast context-position phase versus a deterministic character bank;
* shared direct+character carrier in Q/K versus learned turns only;
* coherent complex value transport versus ordinary real payload averaging;
* zero versus deliberately dispersed Q/K turn biases.

The decoder is an ordinary categorical linear readout.  This is intentional: the
lab is for attention, not the eight-phase output-manifold restriction.

Author: Carter Schonwald + GPT-5.6 Sol experiment helper
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from phase_the_first.qwen3_nano import Config as QwenConfig
from phase_the_first.qwen3_nano import Qwen3Block

ObservationMode = Literal["unit", "chord", "chord_rms"]
PositionMode = Literal[
    "broadcast",
    "characters",
    "root_characters",
    "rope_clocks",
    "gated_broadcast",
    "none",
]
ValueMode = Literal["coherent", "real"]
QKCarrierMode = Literal["shared", "turns_only"]
QKBiasMode = Literal["zero", "uniform"]
ScoreMode = Literal["phase", "real_dot", "real_rope"]
TaskName = Literal["lag", "induction", "induction_near", "induction_far"]

TAU = math.tau


def retract(x: Tensor) -> Tensor:
    return torch.remainder(x + math.pi, TAU) - math.pi


def observe(theta: Tensor, mode: ObservationMode) -> Tensor:
    sine = torch.sin(theta)
    cosine = torch.cos(theta)
    if mode == "unit":
        return torch.cat((sine, cosine), dim=-1)
    chord = torch.cat((sine, cosine - 1.0), dim=-1)
    if mode == "chord":
        return chord
    # Preserve empty=0 while removing the enormous scale penalty incurred when
    # only a few lanes are occupied.  Per-token RMS is analogous to Qwen's
    # normalization, but around the distinguished empty reference.
    rms = chord.float().square().mean(dim=-1, keepdim=True).add(1.0e-6).sqrt()
    return chord / rms


def centered_bit_codebook(vocab: int, lanes: int) -> Tensor:
    if vocab > 256 or lanes < 8:
        raise ValueError("lab byte codebook expects vocab <= 256 and at least 8 lanes")
    token = torch.arange(vocab, dtype=torch.int64)[:, None]
    bit = torch.arange(8, dtype=torch.int64)[None, :]
    bits = torch.bitwise_and(torch.bitwise_right_shift(token, bit), 1).bool()
    phase = torch.where(bits, math.pi / 4.0, -math.pi / 4.0).float()
    if lanes == 8:
        return phase
    return torch.cat((phase, torch.zeros(vocab, lanes - 8)), dim=-1)


@dataclass(frozen=True)
class MicroConfig:
    vocab: int = 16
    residual: int = 31
    layers: int = 3
    heads: int = 5
    phases_per_head: int = 11
    mlp_hidden: int = 61
    observation: ObservationMode = "unit"
    first_layer_observation: ObservationMode | None = None
    first_carrier_fanout: bool = False
    carrier_round_robin: bool = False
    position: PositionMode = "broadcast"
    values: ValueMode = "coherent"
    qk_carrier: QKCarrierMode = "shared"
    qk_bias: QKBiasMode = "zero"
    score_mode: ScoreMode = "phase"
    score_concentration: bool = False
    receiver_position: bool = True
    seed: int = 12345

    @property
    def attention(self) -> int:
        return self.heads * self.phases_per_head

    def validate(self) -> None:
        if self.residual >= self.attention:
            raise ValueError("lab expects attention width larger than residual width")
        if self.residual < 8:
            raise ValueError("residual must hold the eight byte-bit lanes")


class MicroCarrier(nn.Module):
    """Injective direct carrier plus small integer characters, Prime-style."""

    def __init__(self, config: MicroConfig, layer: int) -> None:
        super().__init__()
        config.validate()
        r = config.residual
        a = config.attention
        conv = a - r
        stride_candidates = (1, 2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
        stride = next(
            s
            for s in stride_candidates[layer:] + stride_candidates[:layer]
            if math.gcd(s, r) == 1
        )
        idx = torch.arange(r, dtype=torch.int64)
        direct = torch.remainder(idx * stride + layer * config.phases_per_head, r)
        # The canonical first layer packs the initialized low lanes contiguously,
        # starving most heads of direct input signal.  The fanout treatment only
        # changes layer 0: distribute the eight byte lanes across head chunks and
        # spend the character bank repeatedly around initialized lanes.
        if layer == 0 and config.first_carrier_fanout:
            counts = [r // config.heads] * config.heads
            for h in range(r % config.heads):
                counts[h] += 1
            buckets: list[list[int]] = [[] for _ in range(config.heads)]
            active = list(range(min(8, r)))
            for j, lane in enumerate(active):
                buckets[j % config.heads].append(lane)
            remaining = [lane for lane in range(r) if lane not in active]
            cursor = 0
            for h, target in enumerate(counts):
                need = target - len(buckets[h])
                buckets[h].extend(remaining[cursor : cursor + need])
                cursor += need
            direct = torch.tensor(
                [lane for bucket in buckets for lane in bucket], dtype=torch.int64
            )
            centers = torch.tensor(
                [j % min(8, r) for j in range(conv)], dtype=torch.int64
            )
        else:
            centers = direct[:conv]
        kernels = torch.tensor(
            ((1, 1, -1), (-1, 1, 1), (2, -2, 1), (1, -2, 2), (-2, 2, 1)),
            dtype=torch.float32,
        )
        rows: list[Tensor] = []
        coeffs: list[Tensor] = []
        for j, center in enumerate(centers.tolist()):
            dilation = (1, 2, 3, 5, 7)[j % 5]
            rows.append(
                torch.remainder(
                    torch.tensor((center - dilation, center, center + dilation)), r
                )
            )
            coeffs.append(kernels[j % kernels.shape[0]])
        self.register_buffer("direct", direct)
        self.register_buffer("conv_indices", torch.stack(rows))
        self.register_buffer("conv_coeffs", torch.stack(coeffs))

        # Deterministic distribution across heads, preserving all direct lanes once.
        direct_counts = [r // config.heads] * config.heads
        for h in range(r % config.heads):
            direct_counts[h] += 1
        conv_counts = [conv // config.heads] * config.heads
        for h in range(conv % config.heads):
            conv_counts[h] += 1
        if any(
            d + c != config.phases_per_head
            for d, c in zip(direct_counts, conv_counts, strict=True)
        ):
            # Shuffle one lane at a time until each head is exactly full.
            while True:
                totals = [
                    d + c for d, c in zip(direct_counts, conv_counts, strict=True)
                ]
                hi = max(range(config.heads), key=totals.__getitem__)
                lo = min(range(config.heads), key=totals.__getitem__)
                if totals[hi] == totals[lo]:
                    break
                if conv_counts[hi] > 0:
                    conv_counts[hi] -= 1
                    conv_counts[lo] += 1
                else:
                    direct_counts[hi] -= 1
                    direct_counts[lo] += 1
            if any(
                d + c != config.phases_per_head
                for d, c in zip(direct_counts, conv_counts, strict=True)
            ):
                raise AssertionError("could not pack micro carrier")
        self.direct_counts = tuple(direct_counts)
        self.conv_counts = tuple(conv_counts)
        if config.carrier_round_robin:
            # Distribute the layer permutation across head buckets instead of
            # handing each head one contiguous coordinate slab.  Same direct
            # coordinates, same per-head capacities, different head assignment.
            perm = torch.remainder(
                torch.arange(r, dtype=torch.int64) * stride
                + layer * config.phases_per_head,
                r,
            )
            direct_buckets: list[list[int]] = [[] for _ in range(config.heads)]
            head = 0
            for lane in perm.tolist():
                while len(direct_buckets[head]) >= direct_counts[head]:
                    head = (head + 1) % config.heads
                direct_buckets[head].append(lane)
                head = (head + 1) % config.heads
            direct = torch.tensor(
                [lane for bucket in direct_buckets for lane in bucket],
                dtype=torch.int64,
            )

            centers_all = perm[:conv].tolist()
            center_buckets: list[list[int]] = [[] for _ in range(config.heads)]
            head = 0
            for center in centers_all:
                while len(center_buckets[head]) >= conv_counts[head]:
                    head = (head + 1) % config.heads
                center_buckets[head].append(center)
                head = (head + 1) % config.heads
            rows = []
            coeffs = []
            for h, bucket in enumerate(center_buckets):
                dilation = (1, 2, 3, 5, 7)[h % 5]
                kernel = kernels[h % kernels.shape[0]]
                for center in bucket:
                    rows.append(
                        torch.remainder(
                            torch.tensor(
                                (center - dilation, center, center + dilation)
                            ),
                            r,
                        )
                    )
                    coeffs.append(kernel)
            self.direct.copy_(direct)
            self.conv_indices.copy_(torch.stack(rows))
            self.conv_coeffs.copy_(torch.stack(coeffs))

    def forward(self, theta: Tensor) -> Tensor:
        direct = theta.index_select(-1, self.direct)
        picked = theta[..., self.conv_indices]
        conv = retract((picked * self.conv_coeffs).sum(dim=-1))
        heads: list[Tensor] = []
        di = ci = 0
        for dc, cc in zip(self.direct_counts, self.conv_counts, strict=True):
            heads.append(
                torch.cat((direct[..., di : di + dc], conv[..., ci : ci + cc]), dim=-1)
            )
            di += dc
            ci += cc
        return torch.stack(heads, dim=-2)


class MicroAttention(nn.Module):
    def __init__(self, config: MicroConfig, layer: int) -> None:
        super().__init__()
        self.config = config
        self.carrier = MicroCarrier(config, layer)
        obs = 2 * config.residual
        self.turns = nn.Linear(obs, 3 * config.attention)
        self.payload = nn.Linear(obs, config.attention, bias=False)
        source_width = (
            2 * config.attention if config.values == "coherent" else config.attention
        )
        self.output = nn.Linear(source_width, config.residual, bias=False)

        coeff = torch.arange(1, config.phases_per_head + 1, dtype=torch.float32)
        # Different permutations per head prevent every head receiving the same positional spectrum.
        character_rows = []
        for h in range(config.heads):
            character_rows.append(torch.roll(coeff, shifts=2 * h))
        self.register_buffer("position_characters", torch.stack(character_rows))
        self.position_gain = nn.Parameter(torch.zeros(config.heads, 1))
        if config.score_concentration:
            # Positive per-phase score concentration. Softplus(raw)=1 at init,
            # so this begins exactly at the canonical equal-vote score.
            raw_one = math.log(math.e - 1.0)
            self.score_concentration = nn.Parameter(
                torch.full((config.heads, config.phases_per_head), raw_one)
            )
        else:
            self.register_parameter("score_concentration", None)

    def _heads(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        return x.view(b, t, self.config.heads, self.config.phases_per_head)

    def _position(self, length: int, device: torch.device) -> Tensor:
        t = torch.arange(length, device=device, dtype=torch.float32)
        theta = (math.pi / 2.0) * (t + 1.0) / (length + 2.0)
        if self.config.position == "none":
            return torch.zeros(
                1, length, self.config.heads, self.config.phases_per_head, device=device
            )
        if self.config.position == "broadcast":
            return theta[None, :, None, None].expand(
                1, -1, self.config.heads, self.config.phases_per_head
            )
        if self.config.position == "gated_broadcast":
            return theta[None, :, None, None] * self.position_gain[None, None]
        if self.config.position == "characters":
            return theta[None, :, None, None] * self.position_characters[None, None]
        if self.config.position == "rope_clocks":
            # Native phase analogue of RoPE: each phase lane gets its own
            # geometric-rate sequence clock.  No rectangular Q/K representation
            # is needed because a phase lane already is a complex rotor.
            lane = torch.arange(
                self.config.phases_per_head, device=device, dtype=torch.float32
            )
            omega = 1.0 / (10000.0 ** (lane / max(1, self.config.phases_per_head)))
            return t[None, :, None, None] * omega[None, None, None]
        # True characters of the cyclic context-position group.  Unlike simply
        # multiplying the open-quadrant coordinate, these are orthogonal Fourier
        # modes of the finite position set.
        root = TAU * t / float(length)
        return root[None, :, None, None] * self.position_characters[None, None]

    def _real_rope(self, x: Tensor) -> Tensor:
        # x: [B,T,H,D], with odd prime D allowed; rotate D-1 coordinates.
        d = x.shape[-1]
        pair_width = d - (d % 2)
        paired = x[..., :pair_width]
        tail = x[..., pair_width:]
        even = paired[..., 0::2]
        odd = paired[..., 1::2]
        exponent = torch.arange(0, pair_width, 2, device=x.device, dtype=torch.float32)
        inverse = 1.0 / (10000.0 ** (exponent / max(1, pair_width)))
        position = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        angle = position[:, None] * inverse[None]
        c = torch.cos(angle)[None, :, None]
        s = torch.sin(angle)[None, :, None]
        rotated = torch.stack((even * c - odd * s, even * s + odd * c), dim=-1).flatten(
            -2
        )
        return torch.cat((rotated, tail), dim=-1)

    def forward(self, theta: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        b, t, _ = theta.shape
        obs = observe(theta, self.config.observation)
        qturn, kturn, vturn = self.turns(obs).chunk(3, dim=-1)
        qturn = self._heads(qturn)
        kturn = self._heads(kturn)
        vturn = self._heads(vturn)
        carrier = self.carrier(theta)
        value_phase = carrier + vturn
        if self.config.score_mode in {"real_dot", "real_rope"}:
            query_real = F.rms_norm(qturn, (self.config.phases_per_head,))
            key_real = F.rms_norm(kturn, (self.config.phases_per_head,))
            if self.config.score_mode == "real_rope":
                query_real = self._real_rope(query_real)
                key_real = self._real_rope(key_real)
            query_real = query_real.transpose(1, 2)
            key_real = key_real.transpose(1, 2)
            score = torch.matmul(query_real, key_real.transpose(-2, -1)) / math.sqrt(
                self.config.phases_per_head
            )
            # Coherent value transport still needs a receiver frame.  Preserve
            # the canonical position-rotated receiver by default so real-QK can
            # isolate the routing score computation.  receiver_position=False reproduces
            # the earlier no-position-frame treatment.
            query = carrier + qturn
            if self.config.receiver_position:
                query = query + self._position(t, theta.device)
            qc, qs = torch.cos(query).transpose(1, 2), torch.sin(query).transpose(1, 2)
        else:
            pos = self._position(t, theta.device)
            if self.config.qk_carrier == "shared":
                query = carrier + qturn + pos
                key = carrier + kturn + pos
            else:
                query = qturn + pos
                key = kturn + pos
            score_qc, score_qs = (
                torch.cos(query).transpose(1, 2),
                torch.sin(query).transpose(1, 2),
            )
            kc, ks = torch.cos(key).transpose(1, 2), torch.sin(key).transpose(1, 2)
            if self.config.receiver_position:
                qc, qs = score_qc, score_qs
            else:
                receiver_query = carrier + qturn
                qc, qs = (
                    torch.cos(receiver_query).transpose(1, 2),
                    torch.sin(receiver_query).transpose(1, 2),
                )
            if self.score_concentration is None:
                score = torch.matmul(
                    torch.cat((score_qc, score_qs), dim=-1),
                    torch.cat((kc, ks), dim=-1).transpose(-2, -1),
                ) / math.sqrt(self.config.phases_per_head)
            else:
                concentration = F.softplus(self.score_concentration).to(qc.dtype)
                weighted_q = torch.cat(
                    (
                        score_qc * concentration[None, :, None],
                        score_qs * concentration[None, :, None],
                    ),
                    dim=-1,
                )
                score = (
                    torch.matmul(
                        weighted_q,
                        torch.cat((kc, ks), dim=-1).transpose(-2, -1),
                    )
                    / concentration.square().sum(dim=-1).sqrt()[None, :, None, None]
                )
        mask = torch.ones(t, t, dtype=torch.bool, device=theta.device).tril()
        masked = score.masked_fill(~mask, float("-inf"))
        weight = torch.softmax(masked.float(), dim=-1)

        scalar = self._heads(self.payload(obs)).transpose(1, 2)
        if self.config.values == "real":
            attended = torch.matmul(weight, scalar)
            source = attended.transpose(1, 2).reshape(b, t, self.config.attention)
        else:
            vc, vs = (
                torch.cos(value_phase).transpose(1, 2),
                torch.sin(value_phase).transpose(1, 2),
            )
            real = torch.matmul(weight, scalar * vc)
            imag = torch.matmul(weight, scalar * vs)
            parallel = qc * real + qs * imag
            transverse = qc * imag - qs * real
            source = (
                torch.cat((parallel, transverse), dim=-1)
                .transpose(1, 2)
                .reshape(b, t, -1)
            )
        increment = self.output(source)
        entropy = -(weight * torch.log(weight.clamp_min(1e-9))).sum(dim=-1).mean()
        score_std = score.masked_select(mask[None, None].expand_as(score)).std()
        return increment, {"entropy": entropy, "score_std": score_std}


class MicroSwiGLU(nn.Module):
    def __init__(self, config: MicroConfig) -> None:
        super().__init__()
        width = 2 * config.residual
        self.config = config
        self.gate_value = nn.Linear(width, 2 * config.mlp_hidden)
        self.output = nn.Linear(config.mlp_hidden, config.residual, bias=False)

    def forward(self, theta: Tensor) -> Tensor:
        x = observe(theta, self.config.observation)
        gate, value = self.gate_value(x).chunk(2, dim=-1)
        return self.output(F.silu(gate) * value)


class MicroBlock(nn.Module):
    def __init__(self, config: MicroConfig, layer: int) -> None:
        super().__init__()
        self.attn = MicroAttention(config, layer)
        self.mlp = MicroSwiGLU(config)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight, gain=math.sqrt(2.0))
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        if config.qk_bias == "uniform":
            with torch.no_grad():
                q, k, v = self.attn.turns.bias.view(
                    3, config.heads, config.phases_per_head
                )
                q.uniform_(-math.pi, math.pi)
                k.uniform_(-math.pi, math.pi)
                v.zero_()
        scale = 1.0 / math.sqrt(2.0 * config.layers)
        with torch.no_grad():
            self.attn.output.weight.mul_(scale)
            self.mlp.output.weight.mul_(scale)

    def forward(self, theta: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        dx, telem = self.attn(theta)
        theta = retract(theta + dx)
        theta = retract(theta + self.mlp(theta))
        return theta, telem


class MicroPhaseLM(nn.Module):
    def __init__(self, config: MicroConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer(
            "codebook", centered_bit_codebook(config.vocab, config.residual)
        )
        blocks = []
        for i in range(config.layers):
            layer_config = config
            if i == 0 and config.first_layer_observation is not None:
                layer_config = replace(
                    config, observation=config.first_layer_observation
                )
            blocks.append(MicroBlock(layer_config, i))
        self.blocks = nn.ModuleList(blocks)
        # Ordinary categorical decoder: do not confound attention with Prime's 8-angle decoder.
        self.readout = nn.Linear(2 * config.residual, config.vocab)

    def forward(self, token: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        theta = self.codebook[token]
        entropy = score_std = torch.tensor(0.0, device=token.device)
        for block in self.blocks:
            theta, telem = block(theta)
            entropy = entropy + telem["entropy"]
            score_std = score_std + telem["score_std"]
        logits = self.readout(torch.cat((torch.sin(theta), torch.cos(theta)), dim=-1))
        n = len(self.blocks)
        return logits, {"entropy": entropy / n, "score_std": score_std / n}


class QwenMicroLM(nn.Module):
    """Small Qwen3-architecture control with configurable vocabulary."""

    def __init__(
        self,
        vocab: int = 16,
        fixed_phase_input: bool = False,
        config: QwenConfig | None = None,
        projected_phase_input: bool = False,
    ) -> None:
        super().__init__()
        self.vocab = vocab
        self.fixed_phase_input = fixed_phase_input
        self.projected_phase_input = projected_phase_input
        self.config = config or QwenConfig(
            layers=3,
            model_width=64,
            query_heads=4,
            key_value_heads=1,
            vanilla_intermediate_size=128,
        )
        self.config.validate()
        if projected_phase_input:
            # Fair fixed-encoding treatment: the same 62-wide sin/cos byte
            # observation the phase arms consume, mixed into the residual
            # basis by a learned bias-free projection instead of the
            # zero-pad-plus-scalar-gain path (which bottlenecks the input
            # through one parameter).
            self.register_buffer("codebook", centered_bit_codebook(vocab, 31))
            self.input_projection = nn.Linear(62, self.config.model_width, bias=False)
            nn.init.xavier_normal_(self.input_projection.weight)
        elif fixed_phase_input:
            self.register_buffer("codebook", centered_bit_codebook(vocab, 31))
            self.input_gain = nn.Parameter(torch.tensor(0.02))
        else:
            self.embedding = nn.Embedding(vocab, self.config.model_width)
        self.blocks = nn.ModuleList(
            Qwen3Block(self.config) for _ in range(self.config.layers)
        )
        self.norm = nn.RMSNorm(
            self.config.model_width, eps=self.config.rms_norm_epsilon
        )
        self.readout = nn.Linear(self.config.model_width, vocab, bias=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, token: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if self.projected_phase_input:
            phase = self.codebook[token]
            obs = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
            x = self.input_projection(obs)
        elif self.fixed_phase_input:
            phase = self.codebook[token]
            obs = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
            x = (
                F.pad(obs, (0, self.config.model_width - obs.shape[-1]))
                * self.input_gain
            )
        else:
            x = self.embedding(token)
        pos = torch.arange(token.shape[1], device=token.device, dtype=torch.float32)[
            None
        ].expand(token.shape[0], -1)
        for block in self.blocks:
            x = block(x, pos)
        return self.readout(self.norm(x)), {
            "entropy": torch.tensor(float("nan")),
            "score_std": torch.tensor(float("nan")),
        }


class RealTransformerLM(nn.Module):
    """~100k ordinary pre-norm Transformer control."""

    def __init__(
        self, vocab: int = 16, width: int = 64, layers: int = 3, heads: int = 4
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(64, width)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=heads,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation=F.silu,
            batch_first=True,
            norm_first=True,
            bias=False,
        )
        self.blocks = nn.TransformerEncoder(
            encoder_layer, num_layers=layers, enable_nested_tensor=False
        )
        self.norm = nn.RMSNorm(width)
        self.readout = nn.Linear(width, vocab, bias=False)

    def forward(self, token: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        t = token.shape[1]
        pos = torch.arange(t, device=token.device)
        x = self.embed(token) + self.pos(pos)[None]
        mask = nn.Transformer.generate_square_subsequent_mask(t, device=token.device)
        x = self.blocks(x, mask=mask, is_causal=True)
        return self.readout(self.norm(x)), {
            "entropy": torch.tensor(float("nan")),
            "score_std": torch.tensor(float("nan")),
        }


def lag_batch(
    batch: int, length: int, vocab: int, lag: int, generator: torch.Generator
) -> tuple[Tensor, Tensor, Tensor]:
    x = torch.randint(vocab, (batch, length), generator=generator)
    target = torch.zeros_like(x)
    target[:, lag:] = x[:, :-lag]
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, lag:] = True
    return x, target, mask


def induction_batch(
    batch: int, pairs: int, generator: torch.Generator, pick_mode: str = "random"
) -> tuple[Tensor, Tensor, Tensor]:
    """[k1,v1,...,kn,vn,q] -> value paired with q, final position only."""
    keys = torch.stack(
        [torch.randperm(8, generator=generator)[:pairs] for _ in range(batch)]
    )
    values = torch.randint(8, 16, (batch, pairs), generator=generator)
    if pick_mode == "near":
        pick = torch.full((batch,), pairs - 1, dtype=torch.long)
    elif pick_mode == "far":
        pick = torch.zeros(batch, dtype=torch.long)
    else:
        pick = torch.randint(pairs, (batch,), generator=generator)
    seq = torch.empty(batch, 2 * pairs + 1, dtype=torch.long)
    seq[:, 0 : 2 * pairs : 2] = keys
    seq[:, 1 : 2 * pairs : 2] = values
    seq[:, -1] = keys[torch.arange(batch), pick]
    target = torch.zeros_like(seq)
    target[:, -1] = values[torch.arange(batch), pick]
    mask = torch.zeros_like(seq, dtype=torch.bool)
    mask[:, -1] = True
    return seq, target, mask


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@dataclass(frozen=True)
class RunSpec:
    name: str
    kind: Literal["phase", "real", "qwen", "qwen_fixed"]
    config: MicroConfig | None = None


def specs(seed: int) -> list[RunSpec]:
    base = {"seed": seed}
    return [
        RunSpec("phase_original", "phase", MicroConfig(**base)),
        RunSpec(
            "phase_chord_rms", "phase", MicroConfig(observation="chord_rms", **base)
        ),
        RunSpec(
            "phase_first_chord_rms",
            "phase",
            MicroConfig(first_layer_observation="chord_rms", **base),
        ),
        RunSpec(
            "phase_first_carrier_fanout",
            "phase",
            MicroConfig(first_carrier_fanout=True, **base),
        ),
        RunSpec(
            "phase_carrier_round_robin",
            "phase",
            MicroConfig(carrier_round_robin=True, **base),
        ),
        RunSpec(
            "phase_first_fanout_chord",
            "phase",
            MicroConfig(
                first_carrier_fanout=True, first_layer_observation="chord_rms", **base
            ),
        ),
        RunSpec(
            "phase_character_pos", "phase", MicroConfig(position="characters", **base)
        ),
        RunSpec(
            "phase_root_character_pos",
            "phase",
            MicroConfig(position="root_characters", **base),
        ),
        RunSpec(
            "phase_rope_clocks", "phase", MicroConfig(position="rope_clocks", **base)
        ),
        RunSpec(
            "phase_gated_broadcast",
            "phase",
            MicroConfig(position="gated_broadcast", **base),
        ),
        RunSpec(
            "phase_chord_character",
            "phase",
            MicroConfig(observation="chord_rms", position="characters", **base),
        ),
        RunSpec(
            "phase_chord_character_realV",
            "phase",
            MicroConfig(
                observation="chord_rms", position="characters", values="real", **base
            ),
        ),
        RunSpec(
            "phase_chord_character_turnQK",
            "phase",
            MicroConfig(
                observation="chord_rms",
                position="characters",
                qk_carrier="turns_only",
                **base,
            ),
        ),
        RunSpec("phase_realV", "phase", MicroConfig(values="real", **base)),
        RunSpec("phase_metric", "phase", MicroConfig(score_concentration=True, **base)),
        RunSpec(
            "phase_no_pos_frame", "phase", MicroConfig(receiver_position=False, **base)
        ),
        RunSpec(
            "phase_metric_fanout",
            "phase",
            MicroConfig(score_concentration=True, first_carrier_fanout=True, **base),
        ),
        RunSpec(
            "phase_metric_character",
            "phase",
            MicroConfig(score_concentration=True, position="characters", **base),
        ),
        RunSpec("phase_realQK", "phase", MicroConfig(score_mode="real_rope", **base)),
        RunSpec(
            "phase_realQK_no_rope", "phase", MicroConfig(score_mode="real_dot", **base)
        ),
        RunSpec(
            "phase_realQK_no_pos_frame",
            "phase",
            MicroConfig(score_mode="real_rope", receiver_position=False, **base),
        ),
        RunSpec(
            "phase_realQK_realV",
            "phase",
            MicroConfig(score_mode="real_rope", values="real", **base),
        ),
        RunSpec("phase_turnQK", "phase", MicroConfig(qk_carrier="turns_only", **base)),
        RunSpec("phase_no_pos", "phase", MicroConfig(position="none", **base)),
        RunSpec(
            "phase_original_uniformQK", "phase", MicroConfig(qk_bias="uniform", **base)
        ),
        RunSpec("real_transformer", "real", None),
        RunSpec("qwen_micro", "qwen", None),
        RunSpec("qwen_fixed_phase_input", "qwen_fixed", None),
    ]


def train_one(
    spec: RunSpec, task: TaskName, steps: int, batch: int, seed: int
) -> dict[str, object]:
    torch.manual_seed(seed)
    random.seed(seed)
    generator = torch.Generator().manual_seed(seed + 999)
    if spec.kind == "phase":
        assert spec.config is not None
        model: nn.Module = MicroPhaseLM(spec.config)
    elif spec.kind == "qwen":
        model = QwenMicroLM()
    elif spec.kind == "qwen_fixed":
        model = QwenMicroLM(fixed_phase_input=True)
    else:
        model = RealTransformerLM()
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2.0e-3, betas=(0.9, 0.95), weight_decay=0.01
    )
    start = time.perf_counter()
    first_loss = last_loss = float("nan")
    last_acc = 0.0
    entropy = score_std = float("nan")
    checkpoints: list[dict[str, float | int]] = []
    for step in range(1, steps + 1):
        if task == "lag":
            x, target, mask = lag_batch(batch, 17, 16, 5, generator)
        else:
            mode = (
                "near"
                if task == "induction_near"
                else "far"
                if task == "induction_far"
                else "random"
            )
            x, target, mask = induction_batch(batch, 5, generator, mode)
        logits, telem = model(x)
        loss = F.cross_entropy(logits[mask], target[mask])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            acc = (logits[mask].argmax(dim=-1) == target[mask]).float().mean().item()
        if step == 1:
            first_loss = loss.item()
        last_loss = loss.item()
        last_acc = acc
        entropy = float(telem["entropy"].detach())
        score_std = float(telem["score_std"].detach())
        if step in {1, 10, 25, 50, 100, 200, steps}:
            checkpoints.append(
                {"step": step, "loss_bits": loss.item() / math.log(2), "accuracy": acc}
            )
    elapsed = time.perf_counter() - start

    # Fresh held-out batches, averaged enough to reduce luck.
    model.eval()
    eval_loss = eval_correct = eval_count = 0.0
    with torch.no_grad():
        for _ in range(20):
            if task == "lag":
                x, target, mask = lag_batch(batch, 17, 16, 5, generator)
            else:
                mode = (
                    "near"
                    if task == "induction_near"
                    else "far"
                    if task == "induction_far"
                    else "random"
                )
                x, target, mask = induction_batch(batch, 5, generator, mode)
            logits, _ = model(x)
            eval_loss += F.cross_entropy(
                logits[mask], target[mask], reduction="sum"
            ).item()
            eval_correct += (logits[mask].argmax(dim=-1) == target[mask]).sum().item()
            eval_count += mask.sum().item()
    return {
        "name": spec.name,
        "task": task,
        "parameters": parameter_count(model),
        "train_first_bits": first_loss / math.log(2),
        "train_last_bits": last_loss / math.log(2),
        "train_last_accuracy": last_acc,
        "eval_bits": eval_loss / eval_count / math.log(2),
        "eval_accuracy": eval_correct / eval_count,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "last_attention_entropy": entropy,
        "last_score_std": score_std,
        "checkpoints": checkpoints,
        "config": asdict(spec.config) if spec.config is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=250)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260809)
    parser.add_argument(
        "--task",
        choices=("lag", "induction", "induction_near", "induction_far", "both"),
        default="both",
    )
    parser.add_argument("--only", action="append", default=[])
    args = parser.parse_args()
    torch.set_num_threads(min(8, max(1, torch.get_num_threads())))
    selected = specs(args.seed)
    if args.only:
        wanted = set(args.only)
        selected = [s for s in selected if s.name in wanted]
    tasks: list[TaskName] = ["lag", "induction"] if args.task == "both" else [args.task]
    results = []
    for task in tasks:
        for spec in selected:
            result = train_one(
                spec, task, args.steps, args.batch, args.seed + len(results) * 17
            )
            results.append(result)
            print(json.dumps(result, sort_keys=True), flush=True)
    print(json.dumps({"summary": results}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
