import os, sys, math, argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import statsmodels.api as sm


script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.insert(0, parent_dir)

from Engel_methods import latent_log_income_params, simex_quadratic, npl_fit
# ---------------------------------------------------------------------

parser = argparse.ArgumentParser(description='Optional test argument')

# add mutually‐exclusive flags -a and -k
#group = parser.add_mutually_exclusive_group(required=True)
parser.add_argument(
    '-a', '--aquifer',
    action='store_true',
    help='Use aquifer output directory and progress file'
)
parser.add_argument(
    '-g', '--gecko',
    action='store_true',
    help='Use gecko output directory and progress file'
)

parser.add_argument(
    '-e', '--experiment_name',
    type=str,
    default='',
    help='Experiment name'
)
parser.add_argument(
    '-t', '--test',
    action='store_true',
    help='Enable testing mode'
)
parser.add_argument(
    '-m', '--main_comparison_goal',
    type=str,
    default='method',
    help='Main comparison goal'
)
parser.add_argument(
    '-s', '--splitting_params',
    type=str,
    nargs=3,
    default=['None', 'None', 'None'],
    help='Splitting parameters'
)
parser.add_argument(
    '-n', '--include_nls',
    action='store_true',
    help='Include NLS in the plot'
)

args = parser.parse_args()

# pick progress_file based on flag
if args.aquifer:
    progress_file = os.path.join('jobOutputs_aquifer', 'progress_aquifer.txt')
elif args.gecko:
    progress_file = os.path.join('jobOutputs_gecko', 'progress_gecko.txt')
else:
    progress_file = os.path.join('jobOutputs', 'progress.txt')

testing = args.test

out_dir = os.path.join('data_from_scripts/Engel', args.experiment_name)
# NEW: ensure output dirs exist
os.makedirs(out_dir, exist_ok=True)
os.makedirs(os.path.dirname(progress_file), exist_ok=True)

seed_jitter = 1901
rng_jitter  = np.random.default_rng(seed_jitter)

def decompose_log_variances_ratio(W_vec, rho_ratio):
    lnW = np.log(W_vec)
    s2_w = np.var(lnW, ddof=1)
    sigma_x2 = s2_w / (1.0 + rho_ratio)
    sigma_u2 = rho_ratio * sigma_x2
    mu_x = lnW.mean()
    return sigma_u2, sigma_x2, mu_x

eng = sm.datasets.engel.load_pandas().data.rename(
        columns={'foodexp': 'food', 'income': 'W'})
eng['W']    /= 1000.0      # k-pesos
eng['food'] /= 1000.0
W_obs, Y_obs = eng['W'].values, eng['food'].values

def unique_with_jitter(x, eps=1e-5):
    """Add tiny, random jitter to duplicate entries to avoid singularities."""
    x = x.copy()
    vals, idx, cnt = np.unique(x, return_index=True, return_counts=True)
    dup_vals = vals[cnt > 1]
    for v in dup_vals:
        dup_idx = np.where(x == v)[0]
        jitter = eps * rng_jitter.permutation(len(dup_idx))
        x[dup_idx] += jitter
    return x

W_obs = unique_with_jitter(W_obs)          # jitter first
lnW    = np.log(W_obs)                     # then log

rlm = sm.RLM(Y_obs, sm.add_constant(np.column_stack([lnW, lnW**2])),
             M=sm.robust.norms.HuberT()).fit()
sig_eps2 = rlm.resid.var(ddof=1)

rho_grid = [0.0001, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80]

methods       = ["OLS", "SIMEX", "NPL"]
subset_frac = 0.8
R = 100 if not testing else 5

seed_npl_base   = 13   
seed_simex_base = 2301   

seed = 13
rng_global = np.random.default_rng(seed)

records = []  # will become a DataFrame


subset_indices = [
    rng_global.choice(len(W_obs), size=int(np.floor(subset_frac * len(W_obs))), replace=False)
    for _ in range(R)
]

with open(progress_file, 'w') as pf:
    # outer progress bar over iterations, written to progress_file
    for r, idx_sub in tqdm(enumerate(subset_indices),
                           total=R,
                           desc="Subsample iterations",
                           file=pf):
        
        W_sub, Y_sub = W_obs[idx_sub], Y_obs[idx_sub]
        lnW_sub      = np.log(W_sub)

        result_dict = {}

        
        ols_fit = sm.OLS(Y_sub,
                         np.column_stack([np.ones_like(lnW_sub), lnW_sub, lnW_sub**2])).fit()
        theta_ols = np.asarray(ols_fit.params)
        result_dict["OLS"] = theta_ols

        for rho in tqdm(rho_grid,
                        desc=f"ρ sweep (iter {r})",
                        file=pf, leave=False):
            
            sig_u2, sig_x2, mu_x = decompose_log_variances_ratio(W_sub, rho)
            
            # Set an independent, deterministic seed for SIMEX at each (r, rho)
            np.random.seed(seed_simex_base + r * 1_000_003 + int(round(rho * 1_000_000)))
            theta_simex = simex_quadratic(lnW_sub, Y_sub, W_sub, sig_u2)

            init_theta = np.append(theta_ols, math.sqrt(sig_eps2))
            
            theta_npl  = npl_fit(seed + r, W_sub, Y_sub,
                                  sigma_u2=sig_u2, sigma_eps2=sig_eps2,
                                  sigma_x2=sig_x2,  mu_x=mu_x,
                                  initial_param=init_theta)

            for m, theta in (("OLS", theta_ols),
                             ("SIMEX", theta_simex),
                             ("NPL",   theta_npl)):
                records.append({
                    "reliability": rho,           # now the ratio σ_N²/σ_X²
                    "iteration":   r,
                    "method":      m,
                    "theta_0":     float(theta[0]),
                    "theta_1":     float(theta[1]),
                    "theta_2":     float(theta[2])
                })
        pf.flush()  # ensure progress is written incrementally

df = pd.DataFrame.from_records(records)
all_csv = os.path.join(out_dir, "theta_estimates.csv")
df.to_csv(all_csv, index=False)

summary = (df
           .groupby(["reliability", "method"])
           .agg(sd_theta_0=("theta_0", "std"),
                sd_theta_1=("theta_1", "std"),
                sd_theta_2=("theta_2", "std"))
           .reset_index())
summary.loc[:, ["sd_theta_0", "sd_theta_1", "sd_theta_2"]] *= 100
# Append two rows: mean across rho for SIMEX and NPL-HMC
mean_by_method = (
    summary[summary["method"].isin(["SIMEX", "NPL"])]
    .groupby("method")[["sd_theta_0", "sd_theta_1", "sd_theta_2"]]
    .mean()
    .reset_index()
)
mean_by_method["reliability"] = "MEAN"
# Label NPL as NPL-HMC in the appended summary rows
mean_by_method["method"] = mean_by_method["method"]
# Keep column order consistent
mean_by_method = mean_by_method[["reliability", "method", "sd_theta_0", "sd_theta_1", "sd_theta_2"]]
summary = pd.concat([summary, mean_by_method], ignore_index=True)


sd_csv = os.path.join(out_dir, "theta_stddevs.csv")
summary.to_csv(sd_csv, index=False)


print("✅  Finished.  Outputs saved to:")
print(f"   • {all_csv}")
print(f"   • {sd_csv}")


theta_df = df

# normalise reliability to float with limited precision to avoid floating glitches
theta_df["reliability"] = theta_df["reliability"].astype(float)
# keep only subset rhos
theta_df = theta_df[theta_df["reliability"].round(6).isin([round(r,6) for r in rho_grid])]
# keep only methods of interest
theta_df = theta_df[theta_df["method"].isin(["SIMEX", "NPL"])]

if theta_df.empty:
    raise ValueError("Filtered theta_estimates.csv is empty; check methods and reliabilities present.")

rows = []
for meth, g_m in theta_df.groupby("method"):
    # per iteration, compute variance across rhos for each theta component
    per_iter = []
    for it, g_it in g_m.groupby("iteration"):
        # ensure we have all subset rhos present in this iteration
        # (if not, use whatever is present, but note it)
        g_it = g_it.sort_values("reliability")
        v0 = np.var(g_it["theta_0"].to_numpy(float), ddof=1) if len(g_it) > 1 else 0.0
        v1 = np.var(g_it["theta_1"].to_numpy(float), ddof=1) if len(g_it) > 1 else 0.0
        v2 = np.var(g_it["theta_2"].to_numpy(float), ddof=1) if len(g_it) > 1 else 0.0
        per_iter.append((v0, v1, v2))
    per_iter = np.array(per_iter)  # (#iters, 3)
    mean_v0, mean_v1, mean_v2 = per_iter.mean(axis=0)
    rows.append({
        "method": meth,
        "mean_within_rep_var_across_rho_theta_0": float(mean_v0)*10000,
        "mean_within_rep_var_across_rho_theta_1": float(mean_v1)*10000,
        "mean_within_rep_var_across_rho_theta_2": float(mean_v2)*10000,
        "n_iterations": int(per_iter.shape[0]),
        "n_rho_used": len(rho_grid)
    })

across_df = pd.DataFrame(rows)
across_out = os.path.join(out_dir, "theta_variances_across_rho_subset.csv")
across_df.to_csv(across_out, index=False)

print("\n=== Across-ρ variance (mean over replications of Var across ρ ===")
print(across_df.to_string(index=False))
print(f"Saved → {across_out}")