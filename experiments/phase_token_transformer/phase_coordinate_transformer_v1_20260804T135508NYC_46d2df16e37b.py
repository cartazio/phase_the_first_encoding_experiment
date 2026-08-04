"""Multilayer transformer experiment with typed phase-coordinate transport.

Author: Carter Schonwald

The task is relative retrieval from a shuffled set of records.  Each record has
an ordinary learned content vector and a tuple of coordinates.  The query gives
an anchor coordinate plus a typed offset tuple; the model must return the value
stored at anchor + offset.  Training and evaluation use disjoint combinations
of offsets while sharing every individual factor value.

This separates five mechanisms:

* none: content-only transformer (random-information floor);
* random_rotate: unrelated fixed unit phases with learned score/value use;
* learned_relative: an explicit learned table for each exact relative offset;
* phase_score: group characters used only as a learned attention-score feature;
* phase_rotate: the same characters also rotate complex-paired value channels.

The phase models do not receive the target coordinate.  Each attention layer
learns how query content selects relative-character features and, in the rotate
arm, how those features transport values.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import secrets
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence
from zoneinfo import ZoneInfo

import torch
from torch import Tensor, nn
from torch.nn import functional as F


TAU = 2.0 * math.pi
AUTHOR = "Carter Schonwald"


@dataclass(frozen=True)
class ExperimentConfig:
    moduli: tuple[int, ...] = (11, 13, 17, 19)
    offsets: tuple[int, ...] = (-2, -1, 0, 1, 2)
    harmonics: int = 3
    vocab: int = 32
    memory: int = 16
    d_model: int = 96
    heads: int = 4
    layers: int = 3
    ff_mult: int = 3
    dropout: float = 0.0

    @property
    def factors(self) -> int:
        return len(self.moduli)

    @property
    def relation_width(self) -> int:
        return 2 * self.factors * self.harmonics


def fresh_root() -> str:
    return secrets.token_hex(32)


def derive_seed(root_hex: str, domain: str) -> int:
    root = bytes.fromhex(root_hex)
    digest = hashlib.sha3_256(
        b"phase-coordinate-transformer/v1\0" + domain.encode("utf-8") + b"\0" + root
    ).digest()
    return int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)


def make_generator(device: torch.device, seed: int) -> torch.Generator:
    generator = torch.Generator(device=device.type)
    generator.manual_seed(seed)
    return generator


def offset_combinations(config: ExperimentConfig) -> tuple[Tensor, Tensor]:
    """Return train/test offset tuples with every marginal value in both arms."""
    axes = [torch.tensor(config.offsets, dtype=torch.long) for _ in config.moduli]
    combos = torch.cartesian_prod(*axes)
    # A compositional holdout: no individual factor value is held out.  Only
    # their joint residue class is.  The asymmetric weights prevent the split
    # from collapsing to a simple sum-of-offsets parity rule.
    weights = torch.tensor((1, 2, 3, 5)[: config.factors], dtype=torch.long)
    signature = ((combos + 2) * weights).sum(dim=-1)
    held_out = signature.remainder(5).eq(0)
    train, test = combos[~held_out], combos[held_out]
    for axis in range(config.factors):
        for value in config.offsets:
            if not (train[:, axis] == value).any() or not (test[:, axis] == value).any():
                raise AssertionError("offset split lost a marginal factor value")
    return train, test


@dataclass
class Batch:
    value_ids: Tensor
    coords: Tensor
    query_offsets: Tensor
    target: Tensor


def sample_batch(
    config: ExperimentConfig,
    combinations: Tensor,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator,
) -> Batch:
    factors = config.factors
    moduli = torch.tensor(config.moduli, device=device)
    combo_ids = torch.randint(
        combinations.shape[0], (batch_size,), generator=generator, device=device
    )
    offsets = combinations.to(device)[combo_ids]
    anchor = torch.stack(
        [
            torch.randint(m, (batch_size,), generator=generator, device=device)
            for m in config.moduli
        ],
        dim=-1,
    )
    target_coord = (anchor + offsets).remainder(moduli)

    coords = torch.stack(
        [
            torch.randint(
                m,
                (batch_size, config.memory),
                generator=generator,
                device=device,
            )
            for m in config.moduli
        ],
        dim=-1,
    )
    target_slot = torch.randint(
        config.memory, (batch_size,), generator=generator, device=device
    )
    rows = torch.arange(batch_size, device=device)

    # Remove accidental duplicate target coordinates before inserting the one
    # authoritative record.  Perturbing factor zero is exact in its cyclic group.
    duplicate = coords.eq(target_coord[:, None, :]).all(dim=-1)
    coords[:, :, 0] = torch.where(
        duplicate,
        (coords[:, :, 0] + 1).remainder(config.moduli[0]),
        coords[:, :, 0],
    )
    coords[rows, target_slot] = target_coord

    values = torch.randint(
        config.vocab,
        (batch_size, config.memory),
        generator=generator,
        device=device,
    )
    target = values[rows, target_slot]
    query_marker = torch.full(
        (batch_size, 1), config.vocab, dtype=torch.long, device=device
    )
    value_ids = torch.cat((values, query_marker), dim=1)
    coords = torch.cat((coords, anchor[:, None, :]), dim=1)
    if coords.shape != (batch_size, config.memory + 1, factors):
        raise AssertionError(coords.shape)
    return Batch(value_ids, coords, offsets.remainder(moduli), target)


class RelationFeatures(nn.Module):
    """Typed relative-coordinate features for one experiment arm."""

    def __init__(self, config: ExperimentConfig, kind: str, seed: int):
        super().__init__()
        self.config = config
        self.kind = kind
        width_per_factor = 2 * config.harmonics
        if kind == "learned_relative":
            self.tables = nn.ModuleList(
                [nn.Embedding(modulus, width_per_factor) for modulus in config.moduli]
            )
            for table in self.tables:
                nn.init.normal_(table.weight, std=1.0 / math.sqrt(width_per_factor))
        else:
            self.tables = nn.ModuleList()

        if kind == "random_rotate":
            generator = torch.Generator().manual_seed(seed)
            for factor, modulus in enumerate(config.moduli):
                angle = TAU * torch.rand(
                    modulus, config.harmonics, generator=generator
                )
                self.register_buffer(
                    f"random_phase_{factor}", torch.polar(torch.ones_like(angle), angle)
                )

    @property
    def width(self) -> int:
        return self.config.relation_width

    def _phase_code(self, coords: Tensor) -> Tensor:
        pieces = []
        harmonic = torch.arange(
            1, self.config.harmonics + 1, device=coords.device, dtype=torch.float32
        )
        for factor, modulus in enumerate(self.config.moduli):
            if self.kind == "random_rotate":
                table = getattr(self, f"random_phase_{factor}")
                pieces.append(table[coords[..., factor]])
            else:
                theta = TAU * coords[..., factor].float()[..., None] / modulus
                pieces.append(torch.polar(torch.ones_like(theta * harmonic), theta * harmonic))
        return torch.cat(pieces, dim=-1)

    def forward(self, coords: Tensor) -> Tensor:
        # Output [B, query_position, key_position, relation_width].
        if self.kind == "none":
            shape = (*coords.shape[:2], coords.shape[1], self.width)
            return torch.zeros(shape, device=coords.device, dtype=torch.float32)
        if self.kind == "learned_relative":
            pieces = []
            for factor, modulus in enumerate(self.config.moduli):
                delta = (
                    coords[:, None, :, factor] - coords[:, :, None, factor]
                ).remainder(modulus)
                pieces.append(self.tables[factor](delta))
            return torch.cat(pieces, dim=-1)

        code = self._phase_code(coords)
        relative = code[:, None, :, :] * code[:, :, None, :].conj()
        return torch.view_as_real(relative).flatten(-2)


class CoordinateModulatedAttention(nn.Module):
    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        rotate_values: bool,
        causal: bool = False,
    ):
        super().__init__()
        if config.d_model % config.heads:
            raise ValueError("d_model must be divisible by heads")
        self.config = config
        self.relation = relation
        self.rotate_values = rotate_values
        self.causal = causal
        self.head_dim = config.d_model // config.heads
        if self.head_dim % 2:
            raise ValueError("head dimension must be even for complex value transport")
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model, bias=False)
        self.out = nn.Linear(config.d_model, config.d_model, bias=False)
        self.query_relation = nn.Linear(
            config.d_model, config.heads * relation.width, bias=False
        )
        self.relation_scale = nn.Parameter(torch.full((config.heads,), 0.25))
        if rotate_values:
            complex_dim = self.head_dim // 2
            self.rotation_basis = nn.Parameter(
                torch.randn(config.heads, relation.width, complex_dim, 2)
                / math.sqrt(relation.width)
            )
            self.rotation_mix = nn.Parameter(torch.full((config.heads,), -1.5))
        else:
            self.register_parameter("rotation_basis", None)
            self.register_parameter("rotation_mix", None)

    def forward(self, x: Tensor, coords: Tensor) -> Tensor:
        batch, tokens, _ = x.shape
        heads, head_dim = self.config.heads, self.head_dim
        qkv = self.qkv(x).reshape(batch, tokens, 3, heads, head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = (z.transpose(1, 2) for z in (q, k, v))
        score = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(head_dim)

        relative = self.relation(coords)
        selector = self.query_relation(x).reshape(
            batch, tokens, heads, self.relation.width
        )
        coord_score = torch.einsum("bihr,bijr->bhij", selector, relative)
        coord_score = coord_score / math.sqrt(self.relation.width)
        score = score + self.relation_scale[None, :, None, None] * coord_score

        if self.causal:
            forbidden = torch.triu(
                torch.ones(tokens, tokens, device=x.device, dtype=torch.bool), diagonal=1
            )
        else:
            # Do not let a token solve retrieval by attending to itself.  This
            # is especially important for the final query marker.
            forbidden = torch.eye(tokens, device=x.device, dtype=torch.bool)
        score = score.masked_fill(forbidden[None, None, :, :], float("-inf"))
        attention = torch.softmax(score, dim=-1)

        if self.rotate_values:
            raw = torch.einsum("bijr,hrpc->bhijpc", relative, self.rotation_basis)
            rotation = torch.view_as_complex(raw.contiguous())
            rotation = rotation / rotation.abs().clamp_min(1e-5)
            v_complex = torch.view_as_complex(
                v.reshape(batch, heads, tokens, head_dim // 2, 2).contiguous()
            )
            transported = rotation * v_complex[:, :, None, :, :]
            rotated = torch.einsum(
                "bhij,bhijp->bhip", attention.to(transported.dtype), transported
            )
            rotated_real = torch.view_as_real(rotated).flatten(-2)
            ordinary = torch.einsum("bhij,bhjd->bhid", attention, v)
            mix = torch.sigmoid(self.rotation_mix)[None, :, None, None]
            y = ordinary * (1.0 - mix) + rotated_real * mix
        else:
            y = torch.einsum("bhij,bhjd->bhid", attention, v)
        y = y.transpose(1, 2).reshape(batch, tokens, self.config.d_model)
        return self.out(y)


class PhaseCoupling(nn.Module):
    """Gauge-equivariant nonlinear phase interaction with exact radius retention.

    A bias-free complex-linear field transforms covariantly under a shared phase
    rotation.  ``imag(conj(unit(z)) * field)`` is therefore gauge-invariant and
    can drive a bounded learned rotation of each complex latent coordinate.
    """

    def __init__(self, d_model: int):
        super().__init__()
        if d_model % 2:
            raise ValueError("phase coupling requires an even model width")
        width = d_model // 2
        self.weight_re = nn.Parameter(torch.empty(width, width))
        self.weight_im = nn.Parameter(torch.empty(width, width))
        nn.init.orthogonal_(self.weight_re)
        nn.init.normal_(self.weight_im, std=1.0 / math.sqrt(width))
        self.log_strength = nn.Parameter(torch.full((width,), -1.5))
        self.max_turn = nn.Parameter(torch.full((width,), 0.25))

    def forward(self, x: Tensor) -> Tensor:
        z = torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())
        magnitude = z.abs()
        unit = z / magnitude.clamp_min(1e-6)
        field = torch.complex(
            unit.real @ self.weight_re.T - unit.imag @ self.weight_im.T,
            unit.real @ self.weight_im.T + unit.imag @ self.weight_re.T,
        )
        torque = (unit.conj() * field).imag
        delta = (
            math.pi
            * torch.tanh(self.max_turn)
            * torch.sigmoid(self.log_strength)
            * torch.tanh(torque)
        )
        rotated = z * torch.polar(torch.ones_like(delta), delta)
        return torch.view_as_real(rotated).flatten(-2)


class Block(nn.Module):
    def __init__(
        self,
        config: ExperimentConfig,
        relation: RelationFeatures,
        rotate_values: bool,
        causal: bool = False,
        nonlinear_phase: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(config.d_model)
        self.phase_coupling = PhaseCoupling(config.d_model) if nonlinear_phase else None
        self.attention = CoordinateModulatedAttention(
            config, relation, rotate_values, causal=causal
        )
        self.norm2 = nn.RMSNorm(config.d_model)
        hidden = config.ff_mult * config.d_model
        self.ff = nn.Sequential(
            nn.Linear(config.d_model, 2 * hidden),
            nn.SiLU(),
            nn.Linear(2 * hidden, config.d_model),
        )

    def forward(self, x: Tensor, coords: Tensor) -> Tensor:
        if self.phase_coupling is not None:
            x = self.phase_coupling(x)
        x = x + self.attention(self.norm1(x), coords)
        return x + self.ff(self.norm2(x))


class CoordinateTransformer(nn.Module):
    def __init__(self, config: ExperimentConfig, kind: str, seed: int):
        super().__init__()
        if kind not in {
            "none",
            "random_rotate",
            "learned_relative",
            "phase_score",
            "phase_rotate",
            "phase_coupled",
            "phase_coupled_rotate",
        }:
            raise ValueError(kind)
        relation_kind = {
            "phase_score": "phase",
            "phase_rotate": "phase",
            "phase_coupled": "phase",
            "phase_coupled_rotate": "phase",
        }.get(kind, kind)
        self.config = config
        self.kind = kind
        self.relation = RelationFeatures(config, relation_kind, seed)
        self.value_embedding = nn.Embedding(config.vocab + 1, config.d_model)
        self.type_embedding = nn.Embedding(2, config.d_model)
        self.offset_embeddings = nn.ModuleList(
            [nn.Embedding(modulus, config.d_model) for modulus in config.moduli]
        )
        rotate = kind in {"phase_rotate", "phase_coupled_rotate", "random_rotate"}
        nonlinear_phase = kind in {"phase_coupled", "phase_coupled_rotate"}
        self.blocks = nn.ModuleList(
            [
                Block(
                    config,
                    self.relation,
                    rotate,
                    nonlinear_phase=nonlinear_phase,
                )
                for _ in range(config.layers)
            ]
        )
        self.norm = nn.RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, config.vocab, bias=False)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, batch: Batch) -> Tensor:
        batch_size, tokens = batch.value_ids.shape
        token_types = torch.zeros_like(batch.value_ids)
        token_types[:, -1] = 1
        x = self.value_embedding(batch.value_ids) + self.type_embedding(token_types)
        query_instruction = sum(
            table(batch.query_offsets[:, factor])
            for factor, table in enumerate(self.offset_embeddings)
        )
        x = x.clone()
        x[:, -1] = x[:, -1] + query_instruction
        for block in self.blocks:
            x = block(x, batch.coords)
        return self.head(self.norm(x[:, -1]))


@dataclass(frozen=True)
class ProseDocument:
    document_id: str
    tokens: Tensor
    coords: Tensor


@dataclass
class ProseBatch:
    tokens: Tensor
    targets: Tensor
    coords: Tensor


def load_prose_documents(
    corpus_path: Path,
    ledger_path: Path,
    config: ExperimentConfig,
) -> dict[str, list[ProseDocument]]:
    """Load independently hashed body spans; never train on source delimiters."""
    corpus = corpus_path.read_bytes()
    records = [json.loads(line) for line in ledger_path.read_text().splitlines()]
    documents: dict[str, list[ProseDocument]] = {"train": [], "val": [], "test": []}
    for record in records:
        body = corpus[record["body_start"] : record["body_end"]]
        actual = hashlib.sha256(body).hexdigest()
        if actual != record["payload_sha256"]:
            raise RuntimeError(
                f"payload mismatch for {record['document_id']}: {actual}"
            )
        tokens = torch.frombuffer(bytearray(body), dtype=torch.uint8).long()
        newline = tokens.eq(10)
        previous_newline = torch.cat((torch.zeros(1, dtype=torch.bool), newline[:-1]))
        paragraph = (newline & previous_newline).long().cumsum(dim=0)
        line = newline.long().cumsum(dim=0)
        position = torch.arange(tokens.numel(), dtype=torch.long)
        document_coordinate = int(record["document_id"][:16], 16)
        coords = torch.stack(
            (
                torch.full_like(position, document_coordinate % config.moduli[0]),
                paragraph.remainder(config.moduli[1]),
                line.remainder(config.moduli[2]),
                position.remainder(config.moduli[3]),
            ),
            dim=-1,
        ).to(torch.int32)
        split = record["corpus_split"]
        documents[split].append(
            ProseDocument(record["document_id"], tokens, coords)
        )
    if not all(documents.values()):
        raise RuntimeError(
            f"corpus requires nonempty train/val/test document splits: "
            f"{ {key: len(value) for key, value in documents.items()} }"
        )
    return documents


class ProseSampler:
    def __init__(
        self,
        documents: Sequence[ProseDocument],
        seq_len: int,
        seed: int,
        device: torch.device,
    ):
        self.documents = [doc for doc in documents if doc.tokens.numel() > seq_len + 1]
        if not self.documents:
            raise ValueError("no document is long enough for the requested sequence")
        self.seq_len = seq_len
        self.device = device
        self.random = random.Random(seed)
        self.weights = [doc.tokens.numel() - seq_len for doc in self.documents]

    def batch(self, batch_size: int) -> ProseBatch:
        chosen = self.random.choices(
            range(len(self.documents)), weights=self.weights, k=batch_size
        )
        tokens, targets, coords = [], [], []
        for document_index in chosen:
            document = self.documents[document_index]
            start = self.random.randrange(document.tokens.numel() - self.seq_len)
            window = document.tokens[start : start + self.seq_len + 1]
            tokens.append(window[:-1])
            targets.append(window[1:])
            coords.append(document.coords[start : start + self.seq_len])
        return ProseBatch(
            torch.stack(tokens).to(self.device, non_blocking=True),
            torch.stack(targets).to(self.device, non_blocking=True),
            torch.stack(coords).long().to(self.device, non_blocking=True),
        )


class CausalByteTransformer(nn.Module):
    """Small causal transformer with typed coordinate operators in every layer."""

    def __init__(self, config: ExperimentConfig, kind: str, seed: int):
        super().__init__()
        allowed = {
            "none",
            "random_rotate",
            "learned_relative",
            "phase_score",
            "phase_rotate",
            "phase_coupled",
            "phase_coupled_rotate",
        }
        if kind not in allowed:
            raise ValueError(kind)
        relation_kind = {
            "phase_score": "phase",
            "phase_rotate": "phase",
            "phase_coupled": "phase",
            "phase_coupled_rotate": "phase",
        }.get(kind, kind)
        self.config = config
        self.kind = kind
        self.relation = RelationFeatures(config, relation_kind, seed)
        self.token_embedding = nn.Embedding(256, config.d_model)
        rotate = kind in {"phase_rotate", "phase_coupled_rotate", "random_rotate"}
        nonlinear_phase = kind in {"phase_coupled", "phase_coupled_rotate"}
        self.blocks = nn.ModuleList(
            [
                Block(
                    config,
                    self.relation,
                    rotate,
                    causal=True,
                    nonlinear_phase=nonlinear_phase,
                )
                for _ in range(config.layers)
            ]
        )
        self.norm = nn.RMSNorm(config.d_model)
        self.head = nn.Linear(config.d_model, 256, bias=False)
        self.apply(CoordinateTransformer._init_weights)
        self.head.weight = self.token_embedding.weight

    def forward(self, batch: ProseBatch) -> Tensor:
        x = self.token_embedding(batch.tokens)
        for block in self.blocks:
            x = block(x, batch.coords)
        return self.head(self.norm(x))


@torch.no_grad()
def evaluate(
    model: CoordinateTransformer,
    config: ExperimentConfig,
    combinations: Tensor,
    batches: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> dict[str, float]:
    model.eval()
    generator = make_generator(device, seed)
    total = 0
    correct = 0
    losses = []
    for _ in range(batches):
        batch = sample_batch(config, combinations, batch_size, device, generator)
        logits = model(batch)
        losses.append(float(F.cross_entropy(logits, batch.target)))
        correct += int(logits.argmax(dim=-1).eq(batch.target).sum())
        total += batch_size
    return {"loss": sum(losses) / len(losses), "accuracy": correct / total}


def train_model(
    kind: str,
    config: ExperimentConfig,
    train_combos: Tensor,
    test_combos: Tensor,
    root: str,
    device: torch.device,
    steps: int,
    batch_size: int,
    eval_batches: int,
) -> dict[str, object]:
    init_seed = derive_seed(root, f"model/{kind}")
    torch.manual_seed(init_seed)
    model = CoordinateTransformer(config, kind, init_seed).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    train_generator = make_generator(device, derive_seed(root, "paired/train-batches"))
    initial = evaluate(
        model,
        config,
        test_combos,
        max(2, eval_batches // 4),
        batch_size,
        device,
        derive_seed(root, "paired/initial-eval"),
    )
    curve = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        batch = sample_batch(config, train_combos, batch_size, device, train_generator)
        logits = model(batch)
        loss = F.cross_entropy(logits, batch.target)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"{kind}: non-finite gradient at step {step}")
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append({"step": step, "train_loss": float(loss.detach())})
    elapsed = time.perf_counter() - started
    train_eval = evaluate(
        model,
        config,
        train_combos,
        eval_batches,
        batch_size,
        device,
        derive_seed(root, "paired/train-eval"),
    )
    heldout_eval = evaluate(
        model,
        config,
        test_combos,
        eval_batches,
        batch_size,
        device,
        derive_seed(root, "paired/heldout-eval"),
    )
    return {
        "model": kind,
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "initial_heldout": initial,
        "train": train_eval,
        "heldout_combinations": heldout_eval,
        "curve": curve,
    }


@torch.no_grad()
def evaluate_prose(
    model: CausalByteTransformer,
    sampler: ProseSampler,
    batches: int,
    batch_size: int,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    correct = 0
    for _ in range(batches):
        batch = sampler.batch(batch_size)
        logits = model(batch)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        token_count = batch.targets.numel()
        total_loss += float(loss) * token_count
        total_tokens += token_count
        correct += int(logits.argmax(dim=-1).eq(batch.targets).sum())
    nats = total_loss / total_tokens
    return {
        "nats_per_byte": nats,
        "bits_per_byte": nats / math.log(2.0),
        "byte_accuracy": correct / total_tokens,
    }


def train_prose_model(
    kind: str,
    config: ExperimentConfig,
    documents: dict[str, list[ProseDocument]],
    root: str,
    device: torch.device,
    steps: int,
    batch_size: int,
    eval_batches: int,
    seq_len: int,
    learning_rate: float,
) -> dict[str, object]:
    init_seed = derive_seed(root, f"prose-model/{kind}")
    torch.manual_seed(init_seed)
    model = CausalByteTransformer(config, kind, init_seed).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    train_sampler = ProseSampler(
        documents["train"], seq_len, derive_seed(root, "prose/paired-train"), device
    )
    initial_val_sampler = ProseSampler(
        documents["val"], seq_len, derive_seed(root, "prose/initial-val"), device
    )
    initial = evaluate_prose(
        model, initial_val_sampler, max(2, eval_batches // 4), batch_size
    )
    curve = []
    started = time.perf_counter()
    for step in range(1, steps + 1):
        model.train()
        batch = train_sampler.batch(batch_size)
        logits = model(batch)
        loss = F.cross_entropy(logits.flatten(0, 1), batch.targets.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        if not math.isfinite(grad_norm):
            raise FloatingPointError(f"{kind}: non-finite prose gradient at step {step}")
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == steps:
            curve.append(
                {
                    "step": step,
                    "train_nats_per_byte": float(loss.detach()),
                    "train_bits_per_byte": float(loss.detach()) / math.log(2.0),
                }
            )
    elapsed = time.perf_counter() - started
    train_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["train"], seq_len, derive_seed(root, "prose/train-eval"), device
        ),
        eval_batches,
        batch_size,
    )
    val_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["val"], seq_len, derive_seed(root, "prose/val-eval"), device
        ),
        eval_batches,
        batch_size,
    )
    test_eval = evaluate_prose(
        model,
        ProseSampler(
            documents["test"], seq_len, derive_seed(root, "prose/test-eval"), device
        ),
        eval_batches,
        batch_size,
    )
    return {
        "model": kind,
        "parameters": sum(p.numel() for p in model.parameters()),
        "steps": steps,
        "seconds": elapsed,
        "steps_per_second": steps / elapsed,
        "initial_validation": initial,
        "train": train_eval,
        "validation": val_eval,
        "test": test_eval,
        "curve": curve,
    }


def self_test(device: torch.device) -> None:
    config = ExperimentConfig(d_model=48, heads=4, layers=2, memory=8)
    train_combos, _ = offset_combinations(config)
    generator = make_generator(device, 7812381)
    batch = sample_batch(config, train_combos, 4, device, generator)

    phase = RelationFeatures(config, "phase", 1).to(device)
    shift = torch.stack(
        [torch.randint(m, (4,), generator=generator, device=device) for m in config.moduli],
        dim=-1,
    )
    moduli = torch.tensor(config.moduli, device=device)
    shifted = (batch.coords + shift[:, None, :]).remainder(moduli)
    invariance_error = float((phase(batch.coords) - phase(shifted)).abs().max())
    if invariance_error > 2e-5:
        raise AssertionError(f"phase translation invariance error {invariance_error}")

    random_relation = RelationFeatures(config, "random_rotate", 991).to(device)
    random_shift_error = float(
        (random_relation(batch.coords) - random_relation(shifted)).abs().mean()
    )
    if random_shift_error < 1e-3:
        raise AssertionError("random code unexpectedly became translation invariant")

    coupling = PhaseCoupling(config.d_model).to(device)
    latent = torch.randn(4, 7, config.d_model, generator=generator, device=device)
    angle = torch.tensor(0.731, device=device)
    global_rotation = torch.polar(torch.ones_like(angle), angle)
    latent_complex = torch.view_as_complex(
        latent.reshape(4, 7, config.d_model // 2, 2).contiguous()
    )
    rotated_input = torch.view_as_real(latent_complex * global_rotation).flatten(-2)
    coupled = coupling(latent)
    coupled_rotated = coupling(rotated_input)
    expected_rotated = torch.view_as_real(
        torch.view_as_complex(
            coupled.reshape(4, 7, config.d_model // 2, 2).contiguous()
        )
        * global_rotation
    ).flatten(-2)
    equivariance_error = float(
        (coupled_rotated - expected_rotated).abs().max().detach()
    )
    before_radius = latent_complex.abs()
    after_radius = torch.view_as_complex(
        coupled.reshape(4, 7, config.d_model // 2, 2).contiguous()
    ).abs()
    radius_error = float((before_radius - after_radius).abs().max().detach())
    phase_change = float((coupled - latent).abs().mean().detach())
    if equivariance_error > 2e-5:
        raise AssertionError(f"phase coupling equivariance error {equivariance_error}")
    if radius_error > 2e-5:
        raise AssertionError(f"phase coupling radius error {radius_error}")
    if phase_change < 1e-4:
        raise AssertionError("phase coupling did not produce a nonlinear phase change")

    model = CoordinateTransformer(config, "phase_coupled_rotate", 8128).to(device)
    logits = model(batch)
    loss = F.cross_entropy(logits, batch.target)
    loss.backward()
    if logits.shape != (4, config.vocab):
        raise AssertionError(logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite gradient")
    if len(model.blocks) < 2:
        raise AssertionError("self-test must cover a multilayer model")

    prose = ProseBatch(
        tokens=batch.value_ids.remainder(256),
        targets=torch.roll(batch.value_ids.remainder(256), shifts=-1, dims=1),
        coords=batch.coords,
    )
    prose_model = CausalByteTransformer(config, "phase_coupled", 99182).to(device)
    prose_logits = prose_model(prose)
    prose_loss = F.cross_entropy(prose_logits.flatten(0, 1), prose.targets.flatten())
    prose_loss.backward()
    if prose_logits.shape != (4, config.memory + 1, 256):
        raise AssertionError(prose_logits.shape)
    if not all(
        torch.isfinite(parameter.grad).all()
        for parameter in prose_model.parameters()
        if parameter.grad is not None
    ):
        raise AssertionError("non-finite causal prose gradient")
    print(
        json.dumps(
            {
                "self_test": "passed",
                "device": str(device),
                "phase_translation_invariance_max_error": invariance_error,
                "random_code_translation_change_mean": random_shift_error,
                "phase_coupling_equivariance_max_error": equivariance_error,
                "phase_coupling_radius_max_error": radius_error,
                "phase_coupling_mean_change": phase_change,
                "loss": float(loss.detach()),
                "causal_prose_loss": float(prose_loss.detach()),
            },
            indent=2,
        )
    )


def stamped_json(out_dir: Path, description: str, payload: dict[str, object]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    enriched = {"author": AUTHOR, **payload}
    data = (json.dumps(enriched, indent=2, sort_keys=True) + "\n").encode("utf-8")
    digest = hashlib.sha3_256(data).hexdigest()[:12]
    stamp = datetime.now(ZoneInfo("America/New_York")).strftime("%Y%m%dT%H%M%SNYC")
    path = out_dir / f"{description}_v1_{stamp}_{digest}.json"
    path.write_bytes(data)
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("retrieval", "prose"), default="retrieval")
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
    )
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--root", help="64 hex chars; omitted means fresh system entropy")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results/phase_token_transformer"))
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path(
            "data/phase_prose_corpus_v1_20260804T134524NYC_c0a840af0ebb.txt"
        ),
    )
    parser.add_argument(
        "--ledger",
        type=Path,
        default=Path(
            "data/phase_prose_sources_v1_20260804T134524NYC_c0c054c2b001.jsonl"
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    if args.self_test:
        self_test(device)
        return
    root = args.root or fresh_root()
    if len(root) != 64:
        raise ValueError("root must be exactly 32 bytes encoded as 64 hex characters")
    if args.task == "retrieval":
        config = ExperimentConfig()
        train_combos, test_combos = offset_combinations(config)
        models = args.models or [
            "none",
            "random_rotate",
            "learned_relative",
            "phase_score",
            "phase_rotate",
            "phase_coupled",
            "phase_coupled_rotate",
        ]
        steps = args.steps or 400
        batch_size = args.batch_size or 128
        results = []
        for kind in models:
            print(f"training {kind}", flush=True)
            result = train_model(
                kind,
                config,
                train_combos,
                test_combos,
                root,
                device,
                steps,
                batch_size,
                args.eval_batches,
            )
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
        description = "phase_coordinate_transformer_results"
        payload = {
            "task": args.task,
            "experiment_root": root,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "config": asdict(config),
            "train_offset_combinations": int(train_combos.shape[0]),
            "heldout_offset_combinations": int(test_combos.shape[0]),
            "results": results,
        }
    else:
        config = ExperimentConfig(
            moduli=(11, 97, 193, 257),
            vocab=256,
            memory=args.seq_len,
        )
        documents = load_prose_documents(args.corpus, args.ledger, config)
        models = args.models or [
            "none",
            "random_rotate",
            "learned_relative",
            "phase_score",
            "phase_coupled",
        ]
        steps = args.steps or 300
        batch_size = args.batch_size or 24
        results = []
        for kind in models:
            print(f"training prose {kind}", flush=True)
            result = train_prose_model(
                kind,
                config,
                documents,
                root,
                device,
                steps,
                batch_size,
                args.eval_batches,
                args.seq_len,
                args.learning_rate,
            )
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
        description = "phase_prose_transformer_results"
        payload = {
            "task": args.task,
            "experiment_root": root,
            "device": str(device),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "config": asdict(config),
            "sequence_length": args.seq_len,
            "corpus": str(args.corpus),
            "corpus_sha3_256": hashlib.sha3_256(args.corpus.read_bytes()).hexdigest(),
            "split_documents": {
                split: len(items) for split, items in documents.items()
            },
            "results": results,
        }
    path = stamped_json(args.out, description, payload)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
