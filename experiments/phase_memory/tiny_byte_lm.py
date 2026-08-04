from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_bytes(path: Path) -> torch.Tensor:
    chunks: list[bytes] = []
    with path.open() as f:
        for line in f:
            record = json.loads(line)
            chunks.append(record["text"].encode("utf-8", errors="replace"))
            chunks.append(b"\n")
    return torch.tensor(list(b"".join(chunks)), dtype=torch.long)


def sample_batch(data: Tensor, batch: int, seq: int, generator: torch.Generator) -> tuple[Tensor, Tensor]:
    starts = torch.randint(0, data.numel() - seq - 1, (batch,), generator=generator)
    offsets = torch.arange(seq + 1)
    window = data[starts[:, None] + offsets[None, :]]
    return window[:, :-1], window[:, 1:]


def cview(x: Tensor) -> Tensor:
    return torch.view_as_complex(x.reshape(*x.shape[:-1], -1, 2).contiguous())


def unit(z: Tensor, eps: float = 1e-5) -> Tensor:
    return z / torch.sqrt(z.real.square() + z.imag.square() + eps * eps)


class RealScanMixer(nn.Module):
    def __init__(self, d_model: int, address: int, value: int, modes: int):
        super().__init__()
        self.address, self.value, self.modes = address, value, modes
        self.k = nn.Linear(d_model, address, bias=False)
        self.qr = nn.Linear(d_model, address, bias=False)
        self.qi = nn.Linear(d_model, address, bias=False)
        self.v = nn.Linear(d_model, value, bias=False)
        init_rho = torch.linspace(0.85, 0.995, modes)[:, None].expand(modes, address)
        self.rho_logit = nn.Parameter(torch.logit(init_rho.clamp(1e-4, 1 - 1e-4)))
        self.mode_weight = nn.Parameter(torch.full((modes,), 1.0 / modes))
        self.out = nn.Linear(2 * value, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        b, t, _ = x.shape
        k, qr, qi, v = self.k(x), self.qr(x), self.qi(x), self.v(x)
        rho = torch.sigmoid(self.rho_logit)
        state = x.new_zeros(b, self.modes, self.address, self.value)
        ys = []
        scale = 1.0 / math.sqrt(self.address)
        for i in range(t):
            state = rho[None, :, :, None] * state + k[:, i, None, :, None] * v[:, i, None, None, :]
            yr = torch.einsum("bra,braj,r->bj", qr[:, i, None, :].expand(-1, self.modes, -1), state, self.mode_weight)
            yi = torch.einsum("bra,braj,r->bj", qi[:, i, None, :].expand(-1, self.modes, -1), state, self.mode_weight)
            ys.append(torch.cat([yr, yi], dim=-1) * scale)
        return self.out(torch.stack(ys, dim=1))


class ComplexScanMixer(nn.Module):
    def __init__(self, d_model: int, key: int, value: int, modes: int, phase: bool):
        super().__init__()
        self.key, self.value, self.modes, self.phase = key, value, modes, phase
        self.k = nn.Linear(d_model, 2 * key, bias=False)
        self.q = nn.Linear(d_model, 2 * key, bias=False)
        self.v = nn.Linear(d_model, value, bias=False)
        init_rho = torch.linspace(0.85, 0.995, modes)[:, None].expand(modes, key)
        self.rho_logit = nn.Parameter(torch.logit(init_rho.clamp(1e-4, 1 - 1e-4)))
        theta = torch.linspace(0.0, math.pi, key)[None, :] + torch.linspace(0.0, 0.6, modes)[:, None]
        self.theta = nn.Parameter(theta)
        self.mode_re = nn.Parameter(torch.full((modes,), 1.0 / modes))
        self.mode_im = nn.Parameter(torch.zeros(modes))
        self.out = nn.Linear(2 * value, d_model, bias=False)

    def codes(self, x: Tensor) -> tuple[Tensor, Tensor]:
        q, k = cview(self.q(x)), cview(self.k(x))
        if self.phase:
            q, k = unit(q), unit(k)
        return q, k

    def scan(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        b, t, _ = q.shape
        rho = torch.sigmoid(self.rho_logit)
        lam = torch.polar(rho, self.theta)
        weight = torch.complex(self.mode_re, self.mode_im)
        state = torch.zeros(b, self.modes, self.key, self.value, dtype=torch.complex64, device=q.device)
        ys = []
        scale = 1.0 / math.sqrt(self.key)
        for i in range(t):
            state = lam[None, :, :, None] * state + k[:, i, None, :, None].conj() * v[:, i, None, None, :]
            y = torch.einsum("brd,brdv,r->bv", q[:, i, None, :].expand(-1, self.modes, -1), state, weight)
            ys.append(y * scale)
        return torch.stack(ys, dim=1)

    def forward(self, x: Tensor) -> Tensor:
        q, k = self.codes(x)
        v = self.v(x).to(q.dtype)
        y = self.scan(q, k, v)
        return self.out(torch.view_as_real(y).flatten(-2))


class PhaseLocalMixer(ComplexScanMixer):
    def __init__(self, d_model: int, key: int, value: int, modes: int, window: int):
        super().__init__(d_model, key, value, modes, phase=True)
        self.window = window
        self.log_recency = nn.Parameter(torch.tensor(0.0))
        self.mix_logit = nn.Parameter(torch.tensor(-0.5))

    def forward(self, x: Tensor) -> Tensor:
        q, k = self.codes(x)
        v_real = self.v(x)
        global_y = self.scan(q, k, v_real.to(q.dtype))
        local = []
        recency_strength = self.log_recency.exp()
        for i in range(x.shape[1]):
            lo = max(0, i + 1 - self.window)
            ks = k[:, lo : i + 1]
            vs = v_real[:, lo : i + 1]
            score = torch.einsum("bd,btd->bt", q[:, i], ks.conj()).real / self.key
            recency = torch.linspace(-1.0, 0.0, score.shape[1], device=x.device)
            p = torch.softmax(score + recency_strength * recency, dim=-1)
            local.append(torch.einsum("bt,btv->bv", p, vs))
        local_real = torch.stack(local, dim=1)
        local_y = torch.complex(local_real, torch.zeros_like(local_real))
        mix = torch.sigmoid(self.mix_logit)
        y = (1.0 - mix) * global_y + mix * local_y
        return self.out(torch.view_as_real(y).flatten(-2))


class Block(nn.Module):
    def __init__(self, d_model: int, mixer: nn.Module):
        super().__init__()
        self.n1 = nn.RMSNorm(d_model)
        self.mixer = mixer
        self.n2 = nn.RMSNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.SiLU(), nn.Linear(2 * d_model, d_model))

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.n1(x))
        return x + self.ff(self.n2(x))


class TinyLM(nn.Module):
    def __init__(self, kind: str, d_model: int, address: int, value: int, modes: int, local_window: int):
        super().__init__()
        self.embed = nn.Embedding(256, d_model)
        if kind == "real_linear": mixer = RealScanMixer(d_model, 2 * address, value, modes)
        elif kind == "complex_raw": mixer = ComplexScanMixer(d_model, address, value, modes, phase=False)
        elif kind == "amp_phase": mixer = ComplexScanMixer(d_model, address, value, modes, phase=True)
        elif kind == "phase_local": mixer = PhaseLocalMixer(d_model, address, value, modes, local_window)
        else: raise ValueError(kind)
        self.block = Block(d_model, mixer)
        self.norm = nn.RMSNorm(d_model)
        self.head = nn.Linear(d_model, 256, bias=False)
        self.head.weight = self.embed.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, token: Tensor) -> Tensor:
        return self.head(self.norm(self.block(self.embed(token))))


def evaluate(model: nn.Module, data: Tensor, args, gen: torch.Generator) -> float:
    model.eval(); losses=[]
    with torch.no_grad():
        for _ in range(args.eval_batches):
            x,y=sample_batch(data,args.batch,args.seq,gen)
            losses.append(float(F.cross_entropy(model(x).reshape(-1,256),y.reshape(-1))))
    return float(np.mean(losses))


def main() -> None:
    ap=argparse.ArgumentParser()
    ap.add_argument('--corpus',type=Path,default=Path('corpora/carter_turns_24h_grouped_v1_20260729T1514NYC_690ed1564c8b.jsonl'))
    ap.add_argument('--out',type=Path,default=Path('results/phase_memory_lm'))
    ap.add_argument('--models',nargs='+',default=['real_linear','complex_raw','amp_phase','phase_local'])
    ap.add_argument('--seed',type=int,default=71)
    ap.add_argument('--steps',type=int,default=250)
    ap.add_argument('--batch',type=int,default=12)
    ap.add_argument('--seq',type=int,default=64)
    ap.add_argument('--d-model',type=int,default=48)
    ap.add_argument('--address',type=int,default=8)
    ap.add_argument('--value',type=int,default=16)
    ap.add_argument('--modes',type=int,default=2)
    ap.add_argument('--local-window',type=int,default=8)
    ap.add_argument('--lr',type=float,default=2e-3)
    ap.add_argument('--eval-batches',type=int,default=20)
    ap.add_argument('--threads',type=int,default=1)
    args=ap.parse_args()
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1);set_seed(args.seed)
    args.out.mkdir(parents=True,exist_ok=True)
    raw=load_bytes(args.corpus);cut=int(0.9*raw.numel());train,val=raw[:cut],raw[cut:]
    rows=[]
    for mi,kind in enumerate(args.models):
        set_seed(args.seed)
        model=TinyLM(kind,args.d_model,args.address,args.value,args.modes,args.local_window)
        opt=torch.optim.AdamW(model.parameters(),lr=args.lr,weight_decay=1e-4)
        gen=torch.Generator().manual_seed(args.seed+1000*mi)
        t0=time.perf_counter();curve=[]
        for step in range(1,args.steps+1):
            model.train();x,y=sample_batch(train,args.batch,args.seq,gen);logits=model(x);loss=F.cross_entropy(logits.reshape(-1,256),y.reshape(-1));opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
            if step==1 or step%25==0 or step==args.steps:curve.append({'model':kind,'step':step,'train_nats':float(loss.detach()),'elapsed_seconds':time.perf_counter()-t0})
        elapsed=time.perf_counter()-t0
        eval_gen=torch.Generator().manual_seed(args.seed+90000+mi)
        val_loss=evaluate(model,val,args,eval_gen)
        params=sum(p.numel() for p in model.parameters())
        rows.append({'model':kind,'parameters':params,'steps':args.steps,'train_seconds':elapsed,'ms_per_step':1000*elapsed/args.steps,'validation_nats_per_byte':val_loss,'validation_bits_per_byte':val_loss/math.log(2)})
        torch.save(model.state_dict(),args.out/f'{kind}.pt')
        with (args.out/'curves.jsonl').open('a') as f:
            for r in curve:f.write(json.dumps(r)+'\n')
    with (args.out/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
    (args.out/'config.json').write_text(json.dumps({**vars(args),'corpus':str(args.corpus),'out':str(args.out),'bytes':raw.numel()},indent=2,default=str))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':main()
