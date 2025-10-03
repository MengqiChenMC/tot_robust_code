import sys, os, math, argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import statsmodels.api as sm
from linearmodels.iv import IV2SLS
import pickle
from matplotlib.lines import Line2D

# ---- make project modules visible ------------------------------------------
script_dir  = os.path.dirname(os.path.abspath(__file__))
parent_dir  = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.insert(0, parent_dir)

from Engel_methods import *

# Keep a handle to Engel_methods.simex_quadratic before defining the local bootstrap
_simex_quadratic = simex_quadratic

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

eng = sm.datasets.engel.load_pandas().data.rename(
        columns={'foodexp': 'food', 'income': 'W'})
eng['W']    /= 1000.0      # k-Francs
eng['food'] /= 1000.0

# De-duplicate incomes by tiny jitter (avoids IV singularities)
eps = 1e-5
w_dup, idx, cnt = np.unique(eng['W'], return_index=True, return_counts=True)
for v in w_dup[cnt > 1]:
    dup_idx = np.where(eng['W'] == v)[0]
    eng.loc[dup_idx, 'W'] += eps * np.arange(len(dup_idx))

W_obs, Y_obs = eng['W'].values, eng['food'].values
lnW          = np.log(W_obs)

out_dir = os.path.join('data_from_scripts/Engel', args.experiment_name)
# Create the directory if it does not exist
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

# ----------------------------------------------- σ̂_ε² for all ρ
rlm   = sm.RLM(Y_obs, sm.add_constant(np.column_stack([lnW, lnW**2])),
               M=sm.robust.norms.HuberT()).fit()
sig_eps2 = rlm.resid.var(ddof=1)

reliabilities = [0.0001, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80] if not testing else [0.10, 0.20]
R             = 100 if not testing else 5

# ---- OLS --------------------------------------------------------
ols  = sm.OLS(Y_obs, np.column_stack([np.ones_like(lnW), lnW, lnW**2])).fit()
theta_ols = np.asarray(ols.params) 

# ---- IV-2SLS ----------------------------------------------------
lnW_c = lnW - lnW.mean()                     # centre to avoid collinearity
Z      = np.column_stack([lnW_c**3, lnW_c**2])   # instruments w/out intercept
exog   = np.ones(len(W_obs))                     # intercept
endog  = np.column_stack([lnW, lnW**2])          # two endogenous regressors

try:
    iv_fit = IV2SLS(Y_obs, exog=exog, endog=endog, instruments=Z).fit()
except ValueError as err:                         # rare singular‐matrix case
    print(f'IV2SLS failed ({err}); reverting to OLS.')
    iv_fit = sm.OLS(Y_obs,
                    np.column_stack([np.ones_like(lnW), lnW, lnW**2])).fit()

theta_iv = np.asarray(iv_fit.params)
cov_iv   = (iv_fit.cov if hasattr(iv_fit, "cov")
                       else iv_fit.cov_params().values)

# ------------------------------------------------------------------
# Prediction grid + helper functions -------------------------------
x_grid = np.linspace(W_obs.min(), W_obs.max(), 200)
ln_xg  = np.log(x_grid)

# ===== Uncertainty band helpers =====
ALPHA = 0.05
B_OLS_IV = 4000 if not testing else 800
B_SIMEX_BOOT = 400 if not testing else 100
B_SIMEX_LAMBDA = 80  if not testing else 40

def const_band_and_draws(theta_hat, cov, B=B_OLS_IV, seed=0):
    """Gaussian parameter draws -> mean-function bands on x_grid."""
    rng = np.random.default_rng(seed)
    theta_draws = rng.multivariate_normal(theta_hat, cov, size=B)  # B×3
    preds_all = (theta_draws[:, 0, None] +
                 theta_draws[:, 1, None]*ln_xg +
                 theta_draws[:, 2, None]*ln_xg**2)                 # B×G
    mean = preds_all.mean(0)
    lo   = np.percentile(preds_all, 100*ALPHA/2,       axis=0)
    hi   = np.percentile(preds_all, 100*(1-ALPHA/2),   axis=0)
    return mean, lo, hi, theta_draws

def bands_from_theta_draws(theta_draws):
    """Common routine to map theta-draws (B×3) -> bands on x_grid."""
    preds_all = (theta_draws[:, 0, None] +
                 theta_draws[:, 1, None]*ln_xg +
                 theta_draws[:, 2, None]*ln_xg**2)                 # B×G
    mean = preds_all.mean(0)
    lo   = np.percentile(preds_all, 100*ALPHA/2,       axis=0)
    hi   = np.percentile(preds_all, 100*(1-ALPHA/2),   axis=0)
    return mean, lo, hi

def empirical_weights(x_grid, W_obs):
    """Histogram-based weights approximating the empirical distribution of W on the plotting grid."""
    # bin edges are midpoints of x_grid
    dx_left  = x_grid[1]  - x_grid[0]
    dx_right = x_grid[-1] - x_grid[-2]
    edges = np.r_[x_grid[0] - dx_left/2,
                  0.5*(x_grid[:-1] + x_grid[1:]),
                  x_grid[-1] + dx_right/2]
    counts, _ = np.histogram(W_obs, bins=edges)
    w = counts.astype(float)
    w /= w.sum() if w.sum() > 0 else 1.0
    return w

def reliability_sensitivity(curve_means_by_rho, weights, rho_list):
    """
    curves: dict[rho] -> 1×G mean curve on x_grid
    S = sqrt( mean_rho  sum_i w_i (h_rho(x_i) - hbar(x_i))^2 )
    """
    H = np.stack([curve_means_by_rho[r] for r in rho_list], axis=0)  # Rρ × G
    Hbar = H.mean(axis=0, keepdims=True)                             # 1 × G
    diffs2 = (H - Hbar)**2                                           # Rρ × G
    S2 = (diffs2 * weights[None, :]).sum(axis=1)                     # Rρ
    return float(np.sqrt(S2.mean()))

def const_band(theta_hat, cov, B=1000, seed=0):
    rng   = np.random.default_rng(seed)
    draws = rng.multivariate_normal(theta_hat, cov, size=B)
    preds_all = (draws[:, 0, None] +
                 draws[:, 1, None]*ln_xg +
                 draws[:, 2, None]*ln_xg**2)
    return (preds_all.mean(0),
            np.percentile(preds_all, 2.5,  axis=0),
            np.percentile(preds_all, 97.5, axis=0))

# -------------------- NEW: variance mapping for ρ = Var(N)/Var(log X) --------------------
def latent_log_income_params(W_vec, rho_ratio):
    """
    Given W (levels), with ln W = ln X + N, and ρ = Var(N)/Var(ln X),
    return (sigma_u2, sigma_x2, mu_x) under the Gaussian working model for ln X.
    """
    lnW_local = np.log(np.asarray(W_vec))
    s2_w = np.var(lnW_local, ddof=1)            # Var(ln W) = Var(ln X) + Var(N)
    sigma_x2 = s2_w / (1.0 + float(rho_ratio))  # Var(ln X)
    sigma_u2 = float(rho_ratio) * sigma_x2      # Var(N)
    mu_x     = lnW_local.mean()                 # E[ln X] = E[ln W] under zero-mean N
    return sigma_u2, sigma_x2, mu_x

def simex_quadratic_bootstrap(lnW, Y, rho_ratio, B_boot=400, B_lambda=60,
                              lambdas=(0.5, 1.0, 1.5, 2.0), seed=0):
    """
    Bootstrap uncertainty for SIMEX under the error–variance ratio ρ = Var(N)/Var(ln X).
    For each bootstrap sample, recompute s2_w_b = Var(ln W_b), then set:
        sigma_x2_b = s2_w_b / (1 + ρ),  sigma_u2_b = ρ * sigma_x2_b,
    and run SIMEX on that sample with sigma_u2_b.
    Returns an array of shape (B_boot, 3) with (theta0,theta1,theta2) draws.
    """
    rng = np.random.default_rng(seed)
    n = len(lnW)
    theta_draws = []
    for _ in range(B_boot):
        idx = rng.integers(0, n, size=n)              # row bootstrap
        lnW_b, Y_b = lnW[idx], Y[idx]
        s2_w_b = np.var(lnW_b, ddof=1)
        sigma_x2_b = s2_w_b / (1.0 + float(rho_ratio))
        sigma_u2_b = float(rho_ratio) * sigma_x2_b
        theta_b = _simex_quadratic(lnW_b, Y_b, W=None,
                                   sigma_u2=sigma_u2_b, B=B_lambda,
                                   lambdas=lambdas)
        theta_draws.append(theta_b)
    return np.vstack(theta_draws)
# ----------------------------------------------------------------------------------------

# covariance matrices from the fitted models -----------------------
cov_ols = ols.cov_params()
cov_iv  = (iv_fit.cov if hasattr(iv_fit, "cov") else iv_fit.cov_params().values)

ref_pred = {}
theta_draws_store = {}  # to save for re-plotting

m_, l_, u_, ols_theta_draws = const_band_and_draws(theta_ols, cov_ols, seed=123)
ref_pred['OLS'] = (m_, l_, u_)
theta_draws_store['OLS'] = ols_theta_draws

m_, l_, u_, iv_theta_draws = const_band_and_draws(theta_iv,  cov_iv,  seed=456)
ref_pred['IV']  = (m_, l_, u_)
theta_draws_store['IV'] = iv_theta_draws


def preds(theta):      # helper
    return theta[0] + theta[1]*ln_xg + theta[2]*ln_xg**2

# ================================================================
#  3.  Loop over ρ values (error–variance ratio)
# ================================================================
cmap = plt.cm.viridis
simex_bands, npl_bands = {}, {}
simex_theta_draws, npl_theta_draws = {}, {}
curve_means_for_S = {'SIMEX': {}, 'NPL': {}}

with open(progress_file, 'w') as pf:
    for rho in reliabilities:
        sig_u2, sig_x2, mu_x = latent_log_income_params(W_obs, rho)

        # --- SIMEX: bootstrap uncertainty ----
        simex_thetas = simex_quadratic_bootstrap(
            lnW, Y_obs, rho,
            B_boot=B_SIMEX_BOOT, B_lambda=B_SIMEX_LAMBDA,
            seed=10 + int(1000*rho)
        )                                  # (B_boot × 3)
        simex_theta_draws[rho] = simex_thetas
        simex_bands[rho] = bands_from_theta_draws(simex_thetas)
        curve_means_for_S['SIMEX'][rho] = simex_bands[rho][0]

        # --- NPL: pool posterior draws across seeds ----
        theta_draws_accum = []
        mc_iter = tqdm(range(R), desc=f'ρ = {rho:.2f} – NPL draws',
                       file=pf, leave=False)
        init = np.append(theta_ols, math.sqrt(sig_eps2))
        for r in mc_iter:
            seed = 100 + r
            draws_r = npl_fit(seed, W_obs, Y_obs,
                              sigma_u2=sig_u2, sigma_eps2=sig_eps2,
                              sigma_x2=sig_x2, mu_x=mu_x,
                              initial_param=init, return_draws=True)
            theta_draws_accum.append(draws_r)
        npl_thetas = np.vstack(theta_draws_accum)     # (R*S × 3)
        npl_theta_draws[rho] = npl_thetas
        npl_bands[rho] = bands_from_theta_draws(npl_thetas)
        curve_means_for_S['NPL'][rho] = npl_bands[rho][0]


w_grid = empirical_weights(x_grid, W_obs)

S_simex = reliability_sensitivity(curve_means_for_S['SIMEX'], w_grid, reliabilities)
S_npl   = reliability_sensitivity(curve_means_for_S['NPL'],   w_grid, reliabilities)
S_ols   = 0.0  # ρ-invariant
S_iv    = 0.0  # ρ-invariant

rs_df = pd.DataFrame({
    'method': ['SIMEX','NPL','OLS','IV'],
    'S_index': [S_simex, S_npl, S_ols, S_iv],
    'n_rho': [len(reliabilities)]*4,
    'grid_len': [len(x_grid)]*4,
    'weighting': ['empirical_W']*4
})
rs_df.to_csv(os.path.join(out_dir, 'reliability_sensitivity_index.csv'),
             index=False)


cols_base = {'OLS': '#1f77b4', 'IV': '#ff7f0e'}   # keep reference colours
cmap      = plt.cm.viridis                        # same map for both panels

def add_baselines(ax):
    """scatter + OLS & IV with bands"""
    ax.scatter(W_obs, Y_obs, s=12, alpha=.35, c='grey', label='(W,Y) data')
    for m, c in cols_base.items():
        m_, l_, u_ = ref_pred[m]
        ax.plot(x_grid, m_, c=c, lw=2, label=m)
        ax.fill_between(x_grid, l_, u_, color=c, alpha=.18)


FS_TITLE   = 20
FS_LABEL   = 20
FS_TICKS   = 18
FS_LEGEND  = 20
MARKERSIZE_LEGEND_DATA = 11
SCATTER_SIZE_DATA      = 12
TITLE_PAD  = 4
LEGEND_Y   = 1.02
TOP_RECT   = 0.95

selected_rhos = [0.0001, 0.20, 0.40, 0.60]

def _nearest_key(d, target):
    keys = list(d.keys())
    return min(keys, key=lambda k: abs(float(k) - float(target)))

cmap = plt.cm.viridis
colour_map = {
    selected_rhos[0]: cmap(0.00),
    selected_rhos[1]: cmap(0.20),
    selected_rhos[2]: cmap(0.40),
    selected_rhos[3]: cmap(0.60),
}

y_vals = [Y_obs]
for mdict in (simex_bands, npl_bands):
    for r in selected_rhos:
        k = _nearest_key(mdict, r)
        m, lo, hi = mdict[k]
        y_vals.extend([m, lo, hi])

x_all_min = np.min(np.r_[x_grid, W_obs])
x_all_max = np.max(np.r_[x_grid, W_obs])
xlim = (max(x_all_min * 0.98, 1e-9), x_all_max * 1.02)

y_all = np.concatenate([np.asarray(v).ravel() for v in y_vals])
y_span = np.ptp(y_all)
pad = 0.04 * (y_span if y_span > 0 else 1.0)
ylim = (float(np.min(y_all) - pad), float(np.max(y_all) + pad))

fig, axes = plt.subplots(1, 2, figsize=(18, 6), sharex=True, sharey=True)
panels = [
    ("SIMEX",     simex_bands, axes[0]),
    ("NPL-HMC",   npl_bands,   axes[1]),
]

legend_handles, legend_labels = [], []
legend_handles.append(
    Line2D([], [], linestyle='none', marker='o',
           markersize=MARKERSIZE_LEGEND_DATA,
           markerfacecolor='grey', markeredgecolor='grey',
           alpha=0.8, label='data (W,Y)')
)
legend_labels.append('data (W,Y)')
for r in selected_rhos:
    legend_handles.append(Line2D([], [], color=colour_map[r], lw=2.4, label=fr'$\rho={r:.1f}$'))
    legend_labels.append(fr'$\rho={r:.1f}$')

for title, mdict, ax in panels:
    # data scatter (no baselines)
    ax.scatter(W_obs, Y_obs, s=SCATTER_SIZE_DATA, alpha=0.35, c='grey')

    # selected ρ bands
    for r in selected_rhos:
        k = _nearest_key(mdict, r)
        m, lo, hi = mdict[k]
        c = colour_map[r]
        ax.plot(x_grid, m, lw=2.4, c=c)
        ax.fill_between(x_grid, lo, hi, color=c, alpha=0.18)

    ax.set_xscale('log')
    ax.set_title(title, fontsize=FS_TITLE, pad=TITLE_PAD)
    ax.tick_params(axis='both', which='major', labelsize=FS_TICKS)

axes[0].set_ylabel('Food expenditure $Y$ (k-francs)', fontsize=FS_LABEL)
fig.supxlabel('Income $X$ (k-francs)', fontsize=FS_LABEL)

# Common limits
for ax in axes:
    ax.set_xlim(xlim)
    ax.set_ylim(ylim)

# Shared legend above both panels
fig.legend(handles=legend_handles, labels=legend_labels,
           loc='upper center', ncol=len(legend_handles), frameon=False,
           fontsize=FS_LEGEND, bbox_to_anchor=(0.5, LEGEND_Y))

fig.tight_layout(rect=(0, 0, 1, TOP_RECT))

# Save figure
combined_path = os.path.join(out_dir, 'curves_SIMEX_vs_NPL_selected_rhos.png')
fig.savefig(combined_path, dpi=300, bbox_inches='tight')
plt.close(fig)

print('✅  Finished. Figure saved to:')
print(f'   • {combined_path}')

# --- persist everything needed to re-plot later without re-running sims ---
with open(os.path.join(out_dir, 'plotting_data.pkl'), 'wb') as f:
    pickle.dump({
        'W_obs':        W_obs,
        'Y_obs':        Y_obs,
        'x_grid':       x_grid,
        'ln_xg':        ln_xg,
        'alpha':        ALPHA,
        'reliabilities':reliabilities,
        'ref_pred':     ref_pred,                # OLS/IV mean & bands
        'bands': {
            'SIMEX': simex_bands,
            'NPL':   npl_bands
        },
        'theta_draws': {
            'OLS':   theta_draws_store['OLS'],   # arrays of theta draws
            'IV':    theta_draws_store['IV'],
            'SIMEX': simex_theta_draws,          # dict[rho] -> draws
            'NPL':   npl_theta_draws            # dict[rho] -> draws
        }
    }, f)


B_S = 2000 if not testing else 400
rng = np.random.default_rng(24601)

def _S_reps_from_theta_draws(theta_draws_by_rho, reliabilities, ln_xg, weights, B=B_S):
    """
    For each replicate:
      - sample one theta draw per ρ
      - build curves on ln_xg
      - compute S with the provided weights over x_grid
    Returns an array of S values (length B).
    """
    n_rho = len(reliabilities)
    G     = len(ln_xg)
    reps  = np.empty(B, dtype=float)

    for b in range(B):
        H = np.empty((n_rho, G), dtype=float)
        for j, rho in enumerate(reliabilities):
            draws = theta_draws_by_rho[rho]              # (D × 3)
            idx   = rng.integers(0, draws.shape[0])      # sample 1 draw
            th    = draws[idx]
            H[j, :] = th[0] + th[1]*ln_xg + th[2]*(ln_xg**2)

        Hbar  = H.mean(axis=0, keepdims=True)            # 1 × G
        diffs = H - Hbar
        S2    = (diffs**2 * weights[None, :]).sum(axis=1)  # length n_rho
        reps[b] = float(np.sqrt(S2.mean()))
    return reps

def _summarise_S(S_hat, reps, method):
    return {
        'method': method,
        'S_hat': float(S_hat),
        'S_mean': float(np.mean(reps)),
        'S_sd': float(np.std(reps, ddof=1)),
        'S_q025': float(np.quantile(reps, 0.025)),
        'S_q975': float(np.quantile(reps, 0.975)),
        'B_reps': int(len(reps)),
        'n_rho': int(len(reliabilities)),
        'grid_len': int(len(x_grid)),
        'weighting': 'empirical_W'
    }

# Build CI via parameter-draw resampling (SIMEX & NPL)
S_simex_reps = _S_reps_from_theta_draws(simex_theta_draws, reliabilities, ln_xg, w_grid)
S_npl_reps   = _S_reps_from_theta_draws(npl_theta_draws,   reliabilities, ln_xg, w_grid)

ci_rows = [
    _summarise_S(S_simex, S_simex_reps, 'SIMEX'),
    _summarise_S(S_npl,   S_npl_reps,   'NPL'),
    _summarise_S(S_ols,   np.zeros_like(S_simex_reps), 'OLS'),
    _summarise_S(S_iv,    np.zeros_like(S_simex_reps), 'IV'),
]
ci_df = pd.DataFrame(ci_rows)
ci_path = os.path.join(out_dir, 'reliability_sensitivity_index_ci.csv')
ci_df.to_csv(ci_path, index=False)

print('📦  Saved S-index uncertainty to:', ci_path)
print(ci_df[['method','S_hat','S_q025','S_q975','S_mean','S_sd']])
