# DNase.py
# End-to-end DNase Berkson-style experiment (semi-synthetic W via bin-averaging),
# mirroring CAS.py outputs/plots/tables.

import argparse, os, math, functools, random, itertools, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from tqdm import tqdm
import sys
import pickle
import matplotlib as mpl

# ---------------------------------------------------------------------
# Path setup (match CAS.py)
# ---------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.insert(0, parent_dir)

from CAS_methods import *  # re-use the exact same estimators / evaluation / plotting helpers

# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('-e', '--experiment_name',
                    help='Name of the experiment (used to create output folder)')
parser.add_argument('-a', '--aquifer',
                    action='store_true',
                    help='If set, write tqdm progress to jobOutputs_aquifer')
parser.add_argument('-g', '--gecko',
                    action='store_true',
                    help='If set, write tqdm progress to jobOutputs_gecko')
parser.add_argument(
    '-t', '--test',
    action='store_true',
    help='Enable testing mode'
)
args = parser.parse_args()
testing = args.test
experiment_name = args.experiment_name

dir_path = os.path.join('data_from_scripts/DNase', experiment_name)
os.makedirs(dir_path, exist_ok=True)

if args.aquifer:
    progress_file = os.path.join('jobOutputs_aquifer', 'progress_aquifer.txt')
elif args.gecko:
    progress_file = os.path.join('jobOutputs_gecko', 'progress_gecko.txt')
else:
    progress_file = os.path.join('jobOutputs', 'progress.txt')

# ---------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------
seed = 123
rng = np.random.default_rng(seed)

# ---------------------------------------------------------------------
# Load DNase (user-provided path)
# Expected columns: Run, conc, density  (case-insensitive tolerated)
# ---------------------------------------------------------------------
DNASE_PATH = "/dcs/pg23/u5560591/tot_robust/tot_robust_code/DNase.csv"
df = pd.read_csv(DNASE_PATH)

col_map = {c.lower(): c for c in df.columns}
if ("conc" not in col_map) or ("density" not in col_map):
    raise ValueError(
        f"DNase.csv must contain columns 'conc' and 'density' (case-insensitive). "
        f"Found columns: {list(df.columns)}"
    )

COL_X = col_map["conc"]
COL_Y = col_map["density"]
COL_RUN = col_map.get("run", None)  # optional; not required

df = df[[COL_X, COL_Y] + ([COL_RUN] if COL_RUN is not None else [])].dropna()

X_true = df[COL_X].astype(float).values
Y_raw  = df[COL_Y].astype(float).values

# ---------------------------------------------------------------------
# Construct semi-synthetic Berkson regressor W by coarsening X into bins
# (same spirit as CAS: replace each observation with its within-bin mean).
# Use a modest number of bins so each bin typically contains multiple X-levels.
# ---------------------------------------------------------------------
n_unique_x = len(np.unique(X_true))
K_bins = min(3, max(3, n_unique_x // 2))  # robust default; avoids K > unique levels

# Equal-width bins across the support
edges = np.linspace(X_true.min(), X_true.max(), K_bins + 1)
# digitize into {0,...,K_bins-1}
bin_id = np.digitize(X_true, edges[1:-1], right=False)

W_raw = X_true.copy()
for b in range(K_bins):
    mask = (bin_id == b)
    if mask.any():
        W_raw[mask] = X_true[mask].mean()

# ---------------------------------------------------------------------
# Oracle theta (quadratic OLS on true X) and "true" variances
# (we keep the quadratic working model to plug into your existing code path)
# ---------------------------------------------------------------------
theta_oracle = fit_ols_W(X_true, Y_raw)
sigma_u2, sigma_eps2 = sigma_estimates(W_raw, X_true, Y_raw, theta_oracle)

# ---------------------------------------------------------------------
# Contamination design (Y only): upward shift by shift * SD(Y)
# ---------------------------------------------------------------------
R        = 100 if not testing else 5
m_total  = 5 if not testing else 2
shift    = 6

def contaminate(arr, ratio, shift):
    n   = len(arr)
    k   = int(round(ratio * n))
    idx = rng.choice(n, size=k, replace=False)
    out = arr.copy()
    out[idx] += shift * arr.std()
    return out, idx

ratios_Y = np.linspace(0.05, 0.25, m_total)

# results container
scatter_records = []
records = []

# ---------------------------------------------------------------------
# Monte-Carlo loop (Y only), mirroring CAS.py
# ---------------------------------------------------------------------
with open(progress_file, 'w') as f:
    for iy, rY in enumerate(ratios_Y):
        tqdm.write(f"Currently simulating: rY={rY:.2f}", file=f)

        # fixed contaminated sample (held constant across reps for this rY)
        Yc, idx_Ycont = contaminate(Y_raw, rY, shift=shift)
        Wc = W_raw
        scatter_records.append({'rY': rY, 'Wc': Wc.copy(), 'Yc': Yc.copy()})

        for rep in tqdm(range(R), desc='Monte-Carlo Replications', file=f):
            # per-iteration fixed seed for full reproducibility
            rep_seed = 10_000 * iy + rep
            np.random.seed(rep_seed)
            random.seed(rep_seed)

            # estimators for this replication
            # (SIMEX uses sigma_u2; NPL uses sigma_u2, sigma_eps2 via wrapper)
            estimators = dict(
                OLS   = fit_ols_W,
                SIMEX = functools.partial(fit_simex, sigma_u2=sigma_u2),
                npl_  = make_npl_wrapper(rep_seed, sigma_u2, sigma_eps2)
            )

            df_eval = evaluate_methods(Wc, X_true, Yc,
                                       estimators, theta_oracle,
                                       cont_idx=idx_Ycont)
            df_eval['rep'] = rep
            df_eval['rY']  = rY
            records.append(df_eval)
            tqdm.write("\033[F\033[K", end='\r', file=f)

# ---------------------------------------------------------------------
# Save outputs (match CAS.py filenames/patterns)
# ---------------------------------------------------------------------
scatter_df = pd.DataFrame(scatter_records)
scatter_df.to_csv(os.path.join(dir_path, f'scatter_data_shift_{shift}.csv'), index=False)

results = pd.concat(records, ignore_index=True)
csv_path = os.path.join(dir_path, f'theta_rmse_records_shift_{shift}.csv')
results.to_csv(csv_path, index=False)
print('saved →', csv_path)

summary = (results.groupby(['rY','method'])
                   .θ_RMSE.agg(['mean','std'])
                   .reset_index())
summary.to_csv(os.path.join(dir_path, f'theta_rmse_summary_shift_{shift}.csv'),
               index=False)

summary_Y = (results.groupby(['rY','method'])
                   .Y_RMSE.agg(['mean','std'])
                   .reset_index())
summary_Y.to_csv(os.path.join(dir_path, f'Y_rmse_summary_shift_{shift}.csv'),
               index=False)

# ---------------------------------------------------------------------
# Plot fitted curves grid (match CAS.py)
# ---------------------------------------------------------------------
x_grid = np.linspace(W_raw.min(), W_raw.max(), 200)

mpl.rcParams.update({
    "font.size": 22,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 24,
})

palette = {"OLS": "#1f77b4", "SIMEX": "#2ca02c", "npl_": "#d62728"}
cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
for i, m in enumerate(results["method"].unique()):
    if m not in palette:
        palette[m] = cycle[i % len(cycle)]

label_map = {"OLS": "NLS", "SIMEX": "SIMEX", "npl_": "NPL-HMC"}

ratios_Y = list(ratios_Y)
fig_cols = len(ratios_Y)
fig, axes = plt.subplots(1, fig_cols, figsize=(4.4 * fig_cols, 5),
                         sharex=True, sharey=True)
ax_list = np.atleast_1d(axes)

for j, (rY, ax) in enumerate(zip(ratios_Y, ax_list)):
    subset = results[results["rY"] == rY]
    row = scatter_df[scatter_df["rY"] == rY].iloc[0]

    ax.scatter(row["Wc"], row["Yc"], s=10, alpha=0.15, color="grey", label="(W, Y)")

    present_methods = [m for m in palette if m in subset["method"].unique()]
    for m in present_methods:
        theta_mat = subset.loc[subset["method"] == m, ["θ0", "θ1", "θ2"]].to_numpy()
        preds = (theta_mat[:, 0, None]
                 + theta_mat[:, 1, None] * x_grid
                 + theta_mat[:, 2, None] * (x_grid**2))
        mean = preds.mean(axis=0)
        lo   = np.percentile(preds, 2.5, axis=0)
        hi   = np.percentile(preds, 97.5, axis=0)
        ax.plot(x_grid, mean, lw=2, color=palette[m], label=label_map.get(m, m))
        ax.fill_between(x_grid, lo, hi, color=palette[m], alpha=0.2)

    # oracle curve
    ax.plot(x_grid, quad_fun(theta_oracle, x_grid),
            lw=2, color="black", linestyle="--", label="true curve")

    ax.set_title(f"rY={rY:.2f}")
    ax.set_xlabel(r"$X$")
    if j == 0:
        ax.set_ylabel("Y")

# figure-level legend
by_label = {}
for ax in ax_list:
    h, l = ax.get_legend_handles_labels()
    for handle, label in zip(h, l):
        if label not in by_label:
            by_label[label] = handle

by_label["(W, Y)"] = mpl.lines.Line2D([], [], linestyle="none", marker="o",
                                      markerfacecolor="0.35", markeredgecolor="0.35",
                                      markersize=10, label="(W, Y)")

order = ["(W, Y)", "NLS", "SIMEX", "NPL-HMC", "true curve"]
labels  = [lab for lab in order if lab in by_label]
handles = [by_label[lab] for lab in labels]

plt.tight_layout(rect=[0, 0, 1, 0.88])
fig.legend(handles, labels, loc="upper center", ncol=len(labels),
           frameon=False, bbox_to_anchor=(0.5, 0.98))

plt.savefig(os.path.join(dir_path, f'fitted_curves_grid_shift_{shift}.png'), dpi=300)
plt.show()

with open(os.path.join(dir_path, f'plot_data_shift_{shift}.pkl'), 'wb') as f:
    pickle.dump({
        'x_grid'      : x_grid,
        'results'     : results,
        'scatter_df'  : scatter_df,
        'y_rmse_data' : results[['rY', 'method', 'Y_RMSE']].copy(),
        'meta'        : {
            'dataset'   : 'DNase',
            'dnase_csv' : DNASE_PATH,
            'K_bins'    : K_bins,
            'shift'     : shift
        }
    }, f)