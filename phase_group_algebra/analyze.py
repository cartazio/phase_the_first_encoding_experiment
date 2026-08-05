from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
R = ROOT / 'results'
P = ROOT / 'plots'
P.mkdir(exist_ok=True)

cross_path = R/'cyclic_convolution_crossover.csv'
ntt_path = R/'ntt_timing_summary.csv'
if cross_path.exists() and ntt_path.exists():
    cross = pd.read_csv(cross_path)
    ntt = float(pd.read_csv(ntt_path).set_index('metric').loc['median_total_seconds','value'])
    plt.figure(figsize=(7,4))
    valid = cross['sort_seconds'] >= 0
    plt.loglog(cross.loc[valid,'support_left'], cross.loc[valid,'sort_seconds'], marker='o', label='sparse products + sort')
    plt.loglog(cross['support_left'], cross['accumulate_seconds'], marker='o', label='sparse products + dense accumulator')
    plt.axhline(ntt, linestyle='--', label='full exact NTT convolution')
    plt.xlabel('Support per operand')
    plt.ylabel('Seconds')
    plt.title('Exact convolution backend crossover on Unicode phase group')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(P/'convolution_crossover.png', dpi=180)
    plt.close()

rec_path = R/'sparse_moment_recovery.csv'
if rec_path.exists():
    rec = pd.read_csv(rec_path)
    agg = rec.groupby('sparsity', as_index=False).agg(
        median_total=('total_seconds','median'),
        median_root_scan=('root_scan_seconds','median'),
        median_weight_solve=('weight_solve_seconds','median'),
    )
    plt.figure(figsize=(7,4))
    plt.loglog(agg['sparsity'], agg['median_total'], marker='o', label='total exact decode')
    plt.loglog(agg['sparsity'], agg['median_root_scan'], marker='o', label='root scan')
    plt.loglog(agg['sparsity'], agg['median_weight_solve'], marker='o', label='weight solve')
    plt.xlabel('Sparse atoms S')
    plt.ylabel('Seconds')
    plt.title('Exact recovery from 2S phase moments')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(P/'sparse_moment_recovery.png', dpi=180)
    plt.close()
    agg.to_csv(R/'sparse_moment_recovery_summary.csv', index=False)

ops_path = R/'moment_operation_timings.csv'
if ops_path.exists():
    ops = pd.read_csv(ops_path)
    plt.figure(figsize=(7,4))
    for col, label in [
        ('add_ns_per_moment','add'),
        ('shift_ns_per_moment','translate'),
        ('bind_ns_per_moment','bind'),
        ('difference_ns_per_moment','finite difference'),
    ]:
        plt.semilogx(ops['moments'], ops[col], marker='o', label=label)
    plt.xlabel('Stored phase moments')
    plt.ylabel('Nanoseconds per moment')
    plt.title('Exact finite-field hot-path operations')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(P/'moment_operation_cost.png', dpi=180)
    plt.close()

pt_path = R/'torch_phase_measure_timings.csv'
if pt_path.exists():
    pt = pd.read_csv(pt_path)
    plt.figure(figsize=(7,4))
    for col,label in [
        ('forward_seconds','forward'),
        ('forward_backward_seconds','forward + gradient'),
        ('forward_hvp_seconds','forward + HVP'),
    ]:
        plt.loglog(pt['tokens'], pt[col], marker='o', label=label)
    plt.xlabel('Tokens')
    plt.ylabel('Seconds')
    plt.title('Differentiable 64-moment, width-32 phase measure')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(P/'torch_scaling.png', dpi=180)
    plt.close()

print('plots written')
