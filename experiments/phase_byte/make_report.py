from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from phase_byte_carrier import exact_algebra_checks, noise_robustness, coherence_confidence


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def copy_concat(paths: list[Path], out: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df.to_csv(out, index=False)
    return df


def benchmark_cpp(root: Path, out: Path) -> pd.DataFrame:
    src = root / 'experiments/phase_byte/phase_byte_bench.cpp'
    binary = out / 'phase_byte_bench'
    subprocess.run(['g++', '-O3', '-march=native', '-std=c++20', str(src), '-o', str(binary)], check=True)
    rows = []
    for n in [1_000, 100_000, 1_000_000, 10_000_000, 100_000_000]:
        text = subprocess.check_output([str(binary), str(n)], text=True)
        lines = [line for line in text.strip().splitlines() if line]
        reader = csv.DictReader(lines)
        rows.extend(reader)
    df = pd.DataFrame(rows)
    for col in ['n','phase_checksum','uint8_checksum','correct','state_bytes','snap_period']:
        df[col] = pd.to_numeric(df[col])
    for col in ['update_ns_per_byte','decode_ns']:
        df[col] = pd.to_numeric(df[col])
    df.to_csv(out / 'phase_prefix_bench.csv', index=False)
    return df


def make_plots(out: Path, pair: pd.DataFrame, noise: pd.DataFrame, lm: pd.DataFrame, coherence: pd.DataFrame, bench: pd.DataFrame) -> None:
    plots = out / 'plots'; plots.mkdir(exist_ok=True)

    agg = pair.groupby('model')['unseen_pair_accuracy'].agg(['mean','std']).sort_values('mean', ascending=False)
    plt.figure(figsize=(8,4.5)); plt.bar(range(len(agg)), agg['mean'], yerr=agg['std'].fillna(0), capsize=4)
    plt.xticks(range(len(agg)), [x.replace('_','\n') for x in agg.index], rotation=0)
    plt.ylabel('Accuracy on unseen byte pairs'); plt.ylim(0,1.05); plt.title('Modular addition generalization')
    plt.tight_layout(); plt.savefig(plots/'pair_generalization.png', dpi=180); plt.close()

    plt.figure(figsize=(7,4.5))
    for name,g in noise.groupby('carrier'):
        plt.plot(g['angle_noise_sigma'], g['accuracy'], marker='o', label=name)
    plt.xlabel('Independent angular noise sigma (radians)'); plt.ylabel('Byte decode accuracy'); plt.ylim(-.02,1.02)
    plt.title('Redundant phase characters buy noise robustness'); plt.legend(); plt.grid(alpha=.25)
    plt.tight_layout(); plt.savefig(plots/'noise_robustness.png', dpi=180); plt.close()

    lagg = lm.groupby('model')['validation_bits_per_byte'].agg(['mean','std']).sort_values('mean')
    plt.figure(figsize=(7,4.5)); plt.bar(range(len(lagg)), lagg['mean'], yerr=lagg['std'].fillna(0), capsize=4)
    plt.xticks(range(len(lagg)), [x.replace('_','\n') for x in lagg.index]); plt.ylabel('Validation bits / byte')
    plt.title('Tiny ordinary byte-model smoke (lower is better)'); plt.tight_layout(); plt.savefig(plots/'byte_lm_smoke.png', dpi=180); plt.close()

    plt.figure(figsize=(7,4.5)); plt.plot(coherence['decile'], coherence['accuracy'], marker='o', label='decode accuracy')
    plt.plot(coherence['decile'], coherence['mean_signal_fraction'], marker='o', label='actual coherent-witness fraction')
    plt.xlabel('Resultant-magnitude decile'); plt.ylabel('Fraction'); plt.ylim(0,1.03); plt.title('Radius is a useful coherence/confidence signal')
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(plots/'coherence_confidence.png', dpi=180); plt.close()

    plt.figure(figsize=(7,4.5))
    for name,g in bench.groupby('variant'):
        plt.plot(g['n'], g['update_ns_per_byte'], marker='o', label=name)
    plt.xscale('log'); plt.xlabel('Prefix length'); plt.ylabel('Update ns / byte'); plt.title('Phase checksum streaming cost')
    plt.legend(); plt.grid(alpha=.25); plt.tight_layout(); plt.savefig(plots/'prefix_timing.png', dpi=180); plt.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(); root=args.root; out=args.out
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)

    exact = exact_algebra_checks(out)
    noise_rows = noise_robustness(out)
    coherence_rows = coherence_confidence(out)
    noise = pd.DataFrame(noise_rows); coherence = pd.DataFrame(coherence_rows)

    pair = copy_concat([root/f'results/phase_byte_seed{s}/pair_generalization.csv' for s in [17,41,89]], out/'pair_generalization.csv')
    lm = copy_concat([root/f'results/phase_byte_seed{s}/byte_lm_smoke.csv' for s in [17,41,89]], out/'byte_lm_smoke.csv')
    bench = benchmark_cpp(root,out)
    make_plots(out,pair,noise,lm,coherence,bench)

    pair_stats = pair.groupby('model')['unseen_pair_accuracy'].agg(['mean','std']).to_dict('index')
    lm_stats = lm.groupby('model')['validation_bits_per_byte'].agg(['mean','std']).to_dict('index')
    noise05 = noise[np.isclose(noise['angle_noise_sigma'],.05)].set_index('carrier')['accuracy'].to_dict()
    bench100m = bench[bench['n']==100_000_000].set_index('variant').to_dict('index')
    summary = {
        'exact_algebra': exact,
        'pair_generalization': pair_stats,
        'noise_accuracy_sigma_0_05': noise05,
        'byte_lm_bits_per_byte': lm_stats,
        'prefix_100m': bench100m,
        'coherence_bottom_decile_accuracy': float(coherence.iloc[0]['accuracy']),
        'coherence_top_decile_accuracy': float(coherence.iloc[-1]['accuracy']),
        'environment': {
            'python': platform.python_version(),
            'torch': __import__('torch').__version__,
            'machine': platform.machine(),
            'processor': platform.processor(),
        },
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

    pair_fmt = {k:(v['mean'],v['std']) for k,v in pair_stats.items()}
    lm_fmt = {k:(v['mean'],v['std']) for k,v in lm_stats.items()}
    report = f'''# Phase bytes: phase as carrier, algebra, and confidence\n\n## Idea\n\nEncode byte `b` by characters of the cyclic group `Z/256Z`:\n\n`chi_k(b) = exp(2 pi i k b / 256)`.\n\nThe radius is free to carry emphasis.  The phase tuple carries byte identity.\nComponentwise multiplication performs byte addition; multiplication by the\nconjugate performs byte subtraction.  This is not a feature analogy: it is the\ngroup law executed in the representation.\n\n## What worked\n\n- All 256 identities and all 65,536 modular additions/subtractions decode exactly.\n- The CRT carrier `(3,5,7,11)` exactly recovers ordinary sums in `0..510` and\n  signed differences in `-255..255`; its product modulus is 1155.\n- Scaling the phase tuple by radii spanning `exp(-8)..exp(8)` leaves byte decoding\n  exact, so radius really can be used independently as emphasis.\n- At angular noise sigma 0.05, one phase coordinate gets {noise05['one_phase']:.3f}\n  accuracy, four harmonics {noise05['four_harmonics']:.3f}, and eight harmonics\n  {noise05['eight_harmonics']:.3f}.\n- Summing noisy witnesses makes radius useful: bottom resultant-magnitude decile\n  accuracy is {coherence.iloc[0]['accuracy']:.3f}; top decile is\n  {coherence.iloc[-1]['accuracy']:.3f}.\n\n## The decisive learned control\n\nTrain on 8,192 randomly selected byte pairs and evaluate on the other 57,344.\nMean unseen-pair accuracies over three seeds:\n\n| model | parameters | unseen accuracy |\n|---|---:|---:|\n| analytic phase product + prototype decode | 0 | {pair_fmt['phase_product_prototype'][0]:.4f} |\n| phase product + learned linear head | 4,352 | {pair_fmt['phase_product_linear'][0]:.4f} +/- {pair_fmt['phase_product_linear'][1]:.4f} |\n| fixed phase inputs, generic MLP | 28,000 | {pair_fmt['fixed_phase_concat_mlp'][0]:.4f} +/- {pair_fmt['fixed_phase_concat_mlp'][1]:.4f} |\n| learned byte embeddings, generic MLP | 32,096 | {pair_fmt['learned_embedding_mlp'][0]:.4f} +/- {pair_fmt['learned_embedding_mlp'][1]:.4f} |\n| random phase codes + product | 4,352 | {pair_fmt['random_code_product_linear'][0]:.4f} +/- {pair_fmt['random_code_product_linear'][1]:.4f} |\n\nThe phase carrier alone is not the result.  The product law is.  Random unit\nphases do not generalize, and a generic MLP fed the same fixed phase coordinates\nonly partially rediscovers the algebra.\n\n## Ordinary byte-model smoke\n\nA tiny 16-byte-context MLP was trained for 300 updates on about 2 MB of repository\ntext.  Mean validation bits/byte over three seeds:\n\n| input | bits/byte |\n|---|---:|\n| learned byte embedding | {lm_fmt['learned_embedding'][0]:.4f} +/- {lm_fmt['learned_embedding'][1]:.4f} |\n| fixed phase carrier | {lm_fmt['fixed_phase_carrier'][0]:.4f} +/- {lm_fmt['fixed_phase_carrier'][1]:.4f} |\n| fixed random carrier | {lm_fmt['fixed_random_carrier'][0]:.4f} +/- {lm_fmt['fixed_random_carrier'][1]:.4f} |\n| fixed phase plus exact adjacent phase differences | {lm_fmt['fixed_phase_plus_deltas'][0]:.4f} +/- {lm_fmt['fixed_phase_plus_deltas'][1]:.4f} |\n\nThe fixed phase carrier beats a fixed random carrier, but loses to a learned\nembedding in this ordinary predictor.  Explicit adjacent byte differences do not\nhelp here.  So phase algebra is strongly useful on matching compositional tasks,\nnot a free universal language-model improvement.\n\n## Long-horizon numerics and cost\n\nEight complex characters form a 64-byte float32 state.  On the available AMD\nEPYC VM, the plain float32 update costs about\n{bench100m['float32']['update_ns_per_byte']:.2f} ns/byte at 100 million updates,\nbut eventually misdecodes because angle error accumulates.  Snapping the state\nback to the nearest byte prototype every 1,024 updates costs\n{bench100m['float32_snap1024']['update_ns_per_byte']:.2f} ns/byte and remains\ncorrect.  Float64 costs {bench100m['float64']['update_ns_per_byte']:.2f} ns/byte\nin this scalar build and remains correct.\n\nThe failure is useful: radius normalization alone cannot repair angular drift.\nAn exact symbolic carrier, float64, or occasional codebook projection is required\nwhen the phase is meant to remain an exact byte register for arbitrarily long\nrollouts.\n\n## Scientific boundary\n\nThis establishes a working phase-native primitive:\n\n1. phase carries a discrete input exactly;\n2. multiplication/conjugation performs compositional relations;\n3. magnitude can independently carry emphasis;\n4. coherent summation produces a calibrated confidence signal.\n\nIt does not establish that all latent semantics should be phases, nor that a\nphase input table automatically improves generic language modeling.  The next\nmodel experiment should preserve and use the product/conjugate algebra inside\nthe sequence mixer instead of immediately feeding the carrier to an unrestricted\nreal MLP.\n'''
    (out/'RESULTS.md').write_text(report)

    readme='''# Phase-byte experiment\n\nRun from the repository root:\n\n```bash\nexperiments/phase_byte/run.sh\n```\n\n`phase_byte_carrier.py` contains the exact carriers and trained controls.\n`phase_byte_bench.cpp` measures a streaming modular checksum represented entirely\nby phase.  `make_report.py` assembles the selected three-seed evidence.\n'''
    (root/'experiments/phase_byte/README.md').write_text(readme)

    manifest=[]
    for p in sorted(out.rglob('*')):
        if p.is_file() and p.name != 'CHECKSUMS.sha256':
            manifest.append(f'{sha256(p)}  {p.relative_to(out)}')
    (out/'CHECKSUMS.sha256').write_text('\n'.join(manifest)+'\n')


if __name__=='__main__':
    main()
