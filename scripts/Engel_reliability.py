import sys, os, math, argparse, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm
import statsmodels.api as sm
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

# De-duplicate incomes by tiny jitter (avoids singularities)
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


x_grid = np.linspace(W_obs.min(), W_obs.max(), 200)
ln_xg  = np.log(x_grid)

# ===== Uncertainty band helpers =====
ALPHA = 0.05
B_OLS = 4000 if not testing else 800
B_SIMEX_BOOT = 400 if not testing else 100
B_SIMEX_LAMBDA = 80  if not testing else 40

def const_band_and_draws(theta_hat, cov, B=B_OLS, seed=0):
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

    lnW_local = np.log(np.asarray(W_vec))
    s2_w = np.var(lnW_local, ddof=1)            # Var(ln W) = Var(ln X) + Var(N)
    sigma_x2 = s2_w / (1.0 + float(rho_ratio))  # Var(ln X)
    sigma_u2 = float(rho_ratio) * sigma_x2      # Var(N)
    mu_x     = lnW_local.mean()                 # E[ln X] = E[ln W] under zero-mean N
    return sigma_u2, sigma_x2, mu_x

def simex_quadratic_bootstrap(lnW, Y, rho_ratio, B_boot=400, B_lambda=60,
                              lambdas=(0.5, 1.0, 1.5, 2.0), seed=0):
    rng = np.random.default_rng(seed)
    np.random.seed(seed + 1_000_000)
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

ref_pred = {}
theta_draws_store = {}  # to save for re-plotting

m_, l_, u_, ols_theta_draws = const_band_and_draws(theta_ols, cov_ols, seed=123)
ref_pred['OLS'] = (m_, l_, u_)
theta_draws_store['OLS'] = ols_theta_draws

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

rs_df = pd.DataFrame({
    'method': ['SIMEX','NPL','OLS'],
    'S_index': [S_simex, S_npl, S_ols],
    'n_rho': [len(reliabilities)]*3,
    'grid_len': [len(x_grid)]*3,
    'weighting': ['empirical_W']*3
})
rs_df.to_csv(os.path.join(out_dir, 'reliability_sensitivity_index.csv'),
             index=False)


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
        'ref_pred':     ref_pred,                # OLS mean & bands
        'bands': {
            'SIMEX': simex_bands,
            'NPL':   npl_bands
        },
        'theta_draws': {
            'OLS':   theta_draws_store['OLS'],   # arrays of theta draws
            'SIMEX': simex_theta_draws,          # dict[rho] -> draws
            'NPL':   npl_theta_draws            # dict[rho] -> draws
        }
    }, f)