import argparse, os, math, functools, random, itertools, warnings
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import pickle
import matplotlib as mpl

from scipy.optimize import curve_fit
from scipy.interpolate import UnivariateSpline

# ---------------------------------------------------------------------
# Path setup 
# ---------------------------------------------------------------------
script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.insert(0, parent_dir)

# ---------------------------------------------------------------------
# Import NPL class loader
# ---------------------------------------------------------------------
import importlib

def get_npl_class(module_name: str):
    try:
        module = importlib.import_module(module_name)
        return module.npl
    except ImportError as exc:
        raise ImportError(f"Could not import module '{module_name}'.") from exc
    except AttributeError as exc:
        raise ImportError(f"Module '{module_name}' does not define an 'npl' class.") from exc


# ---------------------------------------------------------------------
# 4-parameter sigmoid: numpy version (for curve_fit) + jax version (for NPL)
# ---------------------------------------------------------------------
def sig4_np(x, a, b, c, d):
    # d + a / (1 + exp(-b (x - c)))
    return d + a / (1.0 + np.exp(-b * (x - c)))

def sig4_fun(theta, x):
    from jax import numpy as jnp
    a, b, c, d = theta[0], theta[1], theta[2], theta[3]
    return d + a / (1.0 + jnp.exp(-b * (x - c)))


# ---------------------------------------------------------------------
# Robust initialisation + safe fitting helpers
# ---------------------------------------------------------------------
def _initial_guess_sig4(x, y):
    x = np.asarray(x)
    y = np.asarray(y)

    # Offset near lower tail, amplitude from upper-lower
    d0 = float(np.percentile(y, 5))
    a0 = float(np.percentile(y, 95) - d0)
    if not np.isfinite(a0) or abs(a0) < 1e-6:
        a0 = float(np.nan_to_num(y.max() - y.min(), nan=1.0, posinf=1.0, neginf=1.0))
        if abs(a0) < 1e-6:
            a0 = 1.0

    c0 = float(np.median(x))

    # slope sign: use correlation if finite
    corr = 0.0
    if np.isfinite(x).all() and np.isfinite(y).all() and np.std(x) > 0 and np.std(y) > 0:
        corr = float(np.corrcoef(x, y)[0, 1])
        if not np.isfinite(corr):
            corr = 0.0
    sign = -1.0 if corr < 0 else 1.0
    b0 = sign * (1.0 / (np.std(x) + 1e-6))

    return np.array([a0, b0, c0, d0], dtype=float)

def fit_nls_sig4(x, y, weights=None, maxfev=20000):
    """
    Returns theta_hat = (a,b,c,d). If weights provided, do weighted NLS
    by passing sigma to curve_fit.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if weights is not None:
        w = np.asarray(weights, dtype=float)[ok]
        w = np.clip(w, 1e-12, np.inf)
        sigma = 1.0 / np.sqrt(w)
    else:
        sigma = None

    p0 = _initial_guess_sig4(x, y)

    # Mildly stabilising bounds: keep midpoint c within observed range; keep b not insane.
    xmin, xmax = float(np.min(x)), float(np.max(x))
    # a and d unbounded; b bounded to avoid overflow; c in [xmin, xmax]
    lower = np.array([-np.inf, -50.0, xmin, -np.inf], dtype=float)
    upper = np.array([ np.inf,  50.0, xmax,  np.inf], dtype=float)

    try:
        popt, _ = curve_fit(
            sig4_np, x, y, p0=p0,
            bounds=(lower, upper),
            sigma=sigma, absolute_sigma=False,
            maxfev=maxfev
        )
        return popt
    except Exception:
        # fallback: return p0 (still finite) if optimisation fails
        return p0


# ---------------------------------------------------------------------
# Heteroscedastic oracle fit (iterative: mean -> log-variance smooth -> weighted mean)
# ---------------------------------------------------------------------
def hetero_oracle_sig4(X, Y, n_iter=4, spline_s=None, eps=1e-8):
    """
    Fit theta_oracle and ghat(X) ≈ Var(Y|X) using an iterative procedure.
    Returns:
      theta_oracle (a,b,c,d),
      ghat_i (variance estimates at each X_i),
      spline_model (UnivariateSpline on sorted X for log-variance)
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    ok = np.isfinite(X) & np.isfinite(Y)
    Xo, Yo = X[ok], Y[ok]

    theta = fit_nls_sig4(Xo, Yo, weights=None)

    # Choose smoothing strength if not given (simple, conservative default)
    if spline_s is None:
        spline_s = 0.6 * len(Xo)

    spline_model = None
    for _ in range(n_iter):
        mu = sig4_np(Xo, *theta)
        r2 = (Yo - mu) ** 2
        z = np.log(r2 + eps)

        # Fit smooth log-variance vs X (sort for spline)
        order = np.argsort(Xo)
        xs, zs = Xo[order], z[order]

        spline_model = UnivariateSpline(xs, zs, s=spline_s)
        log_g = spline_model(Xo)
        ghat = np.exp(log_g)
        # weights proportional to 1/Var
        w = 1.0 / np.clip(ghat, 1e-12, np.inf)

        theta = fit_nls_sig4(Xo, Yo, weights=w)

    # Return ghat at all X positions (including filtered-out -> nan)
    ghat_all = np.full_like(X, np.nan, dtype=float)
    if spline_model is not None:
        ghat_all[ok] = np.exp(spline_model(Xo))
    return theta, ghat_all, spline_model


# ---------------------------------------------------------------------
# Berkson SIMEX for sigmoid4
# ---------------------------------------------------------------------
def simex_berkson_sig4(W, Y, sigma_u2, lambdas=(0.5, 1.0, 1.5), B=40):
    """
    Berkson SIMEX:
      X* = W + N(0, sqrt((1+lambda) sigma_u2))
      fit sigmoid4 to (X*, Y)
      extrapolate each parameter to lambda = -1 via quadratic in t=lambda+1
    """
    W = np.asarray(W, dtype=float)
    Y = np.asarray(Y, dtype=float)
    ok = np.isfinite(W) & np.isfinite(Y)
    Wc, Yc = W[ok], Y[ok]

    coefs_lam = []
    for lam in lambdas:
        thetas = []
        for _ in range(B):
            X_star = Wc + np.random.normal(scale=np.sqrt((1.0 + lam) * sigma_u2), size=len(Wc))
            thetas.append(fit_nls_sig4(X_star, Yc))
        coefs_lam.append(np.mean(thetas, axis=0))
    coefs_lam = np.vstack(coefs_lam)  # shape (|lambdas|, 4)

    t = np.array(lambdas, dtype=float) + 1.0
    theta_simex = []
    for j in range(4):
        # quadratic extrapolation to t=0 (lambda=-1)
        p = np.polyfit(t, coefs_lam[:, j], 2)
        theta_simex.append(np.polyval(p, 0.0))
    return np.asarray(theta_simex, dtype=float)


# ---------------------------------------------------------------------
# NPL wrapper
# ---------------------------------------------------------------------
def npl_fit_sig4(seed, W, Y, sigma_u2, sigma_eps2, initial_param):
    """
    Calls the existing `npl_HMC_imp_real` class with func=sig4_fun.
    Expects it to return a bootstrap sample array; we average to get theta_hat.
    """
    data = np.column_stack((W, Y))

    npl_class = get_npl_class('npl_HMC_imp_real')

    npl_ = npl_class(
        data,
        B=100, m=1, num_pseudos=3,
        c=0.0001, T=100,
        seed=seed,
        lx=-1, ly=-1,
        prior=math.sqrt(sigma_u2),
        func=sig4_fun,
        scale_eps=math.sqrt(sigma_eps2),
        initial_param=initial_param
    )
    npl_.draw_samples()
    sample = np.asarray(npl_.sample)

    # Expect shape (B, 4) or (B, 1, 4); be robust:
    sample = sample.reshape((sample.shape[0], -1))
    if sample.shape[1] < 4:
        raise RuntimeError(f"NPL sample has unexpected shape {sample.shape}; expected at least 4 columns.")
    theta_hat = np.mean(sample[:, :4], axis=0)
    return theta_hat

def make_npl_wrapper_sig4(seed, sigma_u2_true, sigma_eps2_true):
    def _npl(W, Y):
        theta_init = fit_nls_sig4(W, Y)
        init_param = np.append(theta_init, sigma_eps2_true)
        return npl_fit_sig4(
            seed=seed, W=W, Y=Y,
            sigma_u2=sigma_u2_true,
            sigma_eps2=sigma_eps2_true,
            initial_param=init_param
        )
    return _npl


# ---------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------
def evaluate_methods_sig4(W, X, Y, estimators, theta_oracle, cont_idx=None):
    """
    Returns DataFrame with columns:
      method, θ0..θ3, θ_RMSE, Y_RMSE
    Here θ is (a,b,c,d).
    """
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    # sigma_u2 for SIMEX should reflect the current (X - W)
    sigma_u2_now = np.var(X - W, ddof=1)

    out = []
    for name, fitfun in estimators.items():
        if name == 'SIMEX':
            theta = fitfun.func(W, Y, sigma_u2_now)
        else:
            theta = fitfun(W, Y)

        theta = np.asarray(theta, dtype=float)
        if theta.shape[0] != 4:
            theta = theta.reshape(-1)[:4]

        # θ-RMSE
        abs_ref = np.abs(theta_oracle)
        eps = 1e-12
        # floor prevents blow-ups if some oracle components are ~0
        floor = 1e-2 * np.median(abs_ref[abs_ref > eps]) if np.any(abs_ref > eps) else 1.0
        scale = np.maximum(abs_ref, floor)

        mse_theta = np.mean(((theta - theta_oracle) / scale) ** 2)
        theta_rmse = np.sqrt(mse_theta)

        # Prediction RMSE on clean points (exclude contaminated indices)
        yhat = sig4_np(X, *theta)
        if cont_idx is not None and len(cont_idx):
            mask = np.ones_like(Y, dtype=bool)
            mask[cont_idx] = False
            y_rmse = np.sqrt(((Y[mask] - yhat[mask]) ** 2).mean())
        else:
            y_rmse = np.sqrt(((Y - yhat) ** 2).mean())

        out.append((name, *theta, theta_rmse, y_rmse))

    return pd.DataFrame(out, columns=['method', 'θ0', 'θ1', 'θ2', 'θ3', 'θ_RMSE', 'Y_RMSE'])


# ---------------------------------------------------------------------
# Main script
# ---------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument('-e', '--experiment_name', help='Name of the experiment (used to create output folder)')
parser.add_argument('-a', '--aquifer', action='store_true', help='If set, write tqdm progress to jobOutputs_aquifer')
parser.add_argument('-g', '--gecko', action='store_true', help='If set, write tqdm progress to jobOutputs_gecko')
parser.add_argument('-t', '--test', action='store_true', help='Enable testing mode')
parser.add_argument('--lidar_csv', default=None, help='Path to LIDAR csv with columns range,logratio (optional)')
parser.add_argument('--K_bins', type=int, default=20, help='Number of bins to construct W from X')
args = parser.parse_args()

testing = args.test
experiment_name = args.experiment_name or "LIDAR_sig4"

# Sweep K_bins values to check sensitivity to covariate coarsening resolution
K_bins_list = [20]

# Collect per-K results for aggregated summaries
all_results = []

dir_path = os.path.join('data_from_scripts/LIDAR', experiment_name)
os.makedirs(dir_path, exist_ok=True)

if args.aquifer:
    progress_file = os.path.join('jobOutputs_aquifer', 'progress_aquifer.txt')
elif args.gecko:
    progress_file = os.path.join('jobOutputs_gecko', 'progress_gecko.txt')
else:
    progress_file = os.path.join('jobOutputs', 'progress.txt')

seed = 123
rng = np.random.default_rng(seed)

# ------------------ Load LIDAR data ------------------
lidar_path = args.lidar_csv or "/dcs/pg23/u5560591/tot_robust/tot_robust_code/lidar.csv"
if not os.path.exists(lidar_path):
    raise FileNotFoundError(
        f"Could not find LIDAR csv at '{lidar_path}'. Provide --lidar_csv /path/to/lidar.csv. "
        "Expected columns: range, logratio."
    )

df = pd.read_csv(lidar_path)
# Column name normalisation
cols = {c.lower(): c for c in df.columns}
if "range" not in cols or "logratio" not in cols:
    raise ValueError(f"Expected columns 'range' and 'logratio'. Found: {list(df.columns)}")

COL_X = cols["range"]
COL_Y = cols["logratio"]

df = df[[COL_X, COL_Y]].dropna()
X_true = df[COL_X].to_numpy(dtype=float)
Y_raw  = df[COL_Y].to_numpy(dtype=float)

# ------------------ Oracle heteroscedastic fit on (X_true, Y_raw) ------------------
theta_oracle, ghat_X, _ = hetero_oracle_sig4(X_true, Y_raw, n_iter=4)

sigma_eps2 = float(np.nanmean(ghat_X))
if not np.isfinite(sigma_eps2) or sigma_eps2 <= 0:
    # fallback: empirical residual variance under oracle mean
    sigma_eps2 = float(np.var(Y_raw - sig4_np(X_true, *theta_oracle), ddof=1))

# ------------------ Experiment settings ------------------
R       = 100 if not testing else 5
m_total = 5 if not testing else 2
shift   = 6.0

ratios_Y = np.linspace(0.05, 0.25, m_total)

def contaminate_local_sd(Y, ratio, shift, local_var):
    """
    Add shift * sqrt(local_var_i) to a random subset of Y.
    local_var is evaluated at X_true (ghat_X).
    """
    n = len(Y)
    k = int(round(ratio * n))
    idx = rng.choice(n, size=k, replace=False)
    out = Y.copy()
    local_sd = np.sqrt(np.clip(local_var, 1e-12, np.inf))
    out[idx] += shift * local_sd[idx]
    return out, idx

# Fonts
mpl.rcParams.update({
    "font.size": 22,
    "axes.titlesize": 22,
    "axes.labelsize": 22,
    "xtick.labelsize": 22,
    "ytick.labelsize": 22,
    "legend.fontsize": 24,
})

palette = {"NLS": "#1f77b4", "SIMEX": "#2ca02c", "NPL-HMC": "#d62728"}
label_map = {"NLS": "NLS", "SIMEX": "SIMEX", "NPL-HMC": "NPL-HMC"}

class _SimexWrap:
    def __init__(self, func):
        self.func = func

# ------------------ Sweep over K_bins ------------------
with open(progress_file, 'w') as f:
    for K_bins in K_bins_list:
        tqdm.write(f"===== Running K_bins={K_bins} =====", file=f)

        # Reset RNG so contamination indices are comparable across K_bins
        rng = np.random.default_rng(seed)

        # ------------------ Construct W via bin-averaging ------------------
        xmin, xmax = float(np.min(X_true)), float(np.max(X_true))
        bin_edges = np.linspace(xmin, xmax, K_bins + 1)
        bin_id = np.clip(np.digitize(X_true, bin_edges, right=False) - 1, 0, K_bins - 1)

        W_raw = np.empty_like(X_true)
        for b in range(K_bins):
            mask = (bin_id == b)
            if mask.any():
                W_raw[mask] = np.mean(X_true[mask])

        sigma_u2 = np.var(X_true - W_raw, ddof=1)

        # Grid for plotting
        x_grid = np.linspace(W_raw.min(), W_raw.max(), 200)

        # Results containers (per K_bins)
        scatter_records = []
        records = []

        # ------------------ Monte-Carlo loop ------------------
        for iy, rY in enumerate(ratios_Y):
            tqdm.write(f"Currently simulating: K_bins={K_bins}, rY={rY:.2f}", file=f)

            # Fixed contaminated sample for this rY (held constant across reps)
            Yc, idx_Ycont = contaminate_local_sd(Y_raw, rY, shift=shift, local_var=ghat_X)
            Wc = W_raw
            scatter_records.append({'K_bins': K_bins, 'rY': rY, 'Wc': Wc.copy(), 'Yc': Yc.copy()})

            for rep in tqdm(range(R), desc='Monte-Carlo Replications', file=f):
                rep_seed = 10_000 * iy + rep
                np.random.seed(rep_seed)
                random.seed(rep_seed)

                estimators_wrapped = {
                    "NLS": lambda W, Y: fit_nls_sig4(W, Y),
                    "SIMEX": _SimexWrap(simex_berkson_sig4),
                    "NPL-HMC": make_npl_wrapper_sig4(rep_seed, sigma_u2, sigma_eps2),
                }

                df_eval = evaluate_methods_sig4(
                    W=Wc, X=X_true, Y=Yc,
                    estimators=estimators_wrapped,
                    theta_oracle=theta_oracle,
                    cont_idx=idx_Ycont
                )
                df_eval['rep'] = rep
                df_eval['rY'] = rY
                df_eval['K_bins'] = K_bins
                records.append(df_eval)

                tqdm.write("\033[F\033[K", end='\r', file=f)

        # ------------------ Save per-K scatter + records ------------------
        scatter_df = pd.DataFrame(scatter_records)
        scatter_df.to_csv(os.path.join(dir_path, f'scatter_data_shift_{shift}_Kbins_{K_bins}.csv'), index=False)

        results = pd.concat(records, ignore_index=True)
        csv_path = os.path.join(dir_path, f'theta_rmse_records_shift_{shift}_Kbins_{K_bins}.csv')
        results.to_csv(csv_path, index=False)
        print('saved →', csv_path)

        # ------------------ Plot fitted curves grid (per K_bins) ------------------
        ratios_Y_list = list(ratios_Y)
        fig_cols = len(ratios_Y_list)
        fig, axes = plt.subplots(1, fig_cols, figsize=(4.4 * fig_cols, 5),
                                 sharex=True, sharey=True)
        ax_list = np.atleast_1d(axes)

        for j, (rY, ax) in enumerate(zip(ratios_Y_list, ax_list)):
            subset = results[results["rY"] == rY]
            row = scatter_df[scatter_df["rY"] == rY].iloc[0]

            ax.scatter(row["Wc"], row["Yc"], s=10, alpha=0.15, color="grey", label="(W, Y)")

            present_methods = [m for m in ["NLS", "SIMEX", "NPL-HMC"] if m in subset["method"].unique()]
            for m in present_methods:
                theta_mat = subset.loc[subset["method"] == m, ["θ0", "θ1", "θ2", "θ3"]].to_numpy()
                preds = sig4_np(
                    x_grid[None, :],
                    theta_mat[:, 0, None],
                    theta_mat[:, 1, None],
                    theta_mat[:, 2, None],
                    theta_mat[:, 3, None]
                )
                mean = preds.mean(axis=0)
                lo = np.percentile(preds, 2.5, axis=0)
                hi = np.percentile(preds, 97.5, axis=0)
                ax.plot(x_grid, mean, lw=2, color=palette[m], label=label_map.get(m, m))
                ax.fill_between(x_grid, lo, hi, color=palette[m], alpha=0.2)

            ax.plot(x_grid, sig4_np(x_grid, *theta_oracle),
                    lw=2, color="black", linestyle="--", label="oracle curve")

            ax.set_title(f"rY={rY:.2f}")
            ax.set_xlabel(r"$W$")
            if j == 0:
                ax.set_ylabel("Y")

        by_label = {}
        for ax in ax_list:
            h, l = ax.get_legend_handles_labels()
            for handle, label in zip(h, l):
                if label not in by_label:
                    by_label[label] = handle

        by_label["(W, Y)"] = mpl.lines.Line2D([], [], linestyle="none", marker="o",
                                              markerfacecolor="0.35", markeredgecolor="0.35",
                                              markersize=10, label="(W, Y)")

        order = ["(W, Y)", "NLS", "SIMEX", "NPL-HMC", "oracle curve"]
        labels = [lab for lab in order if lab in by_label]
        handles = [by_label[lab] for lab in labels]

        plt.tight_layout(rect=[0, 0, 1, 0.88])
        fig.legend(handles, labels, loc="upper center", ncol=len(labels),
                   frameon=False, bbox_to_anchor=(0.5, 0.98))

        plt.savefig(os.path.join(dir_path, f'fitted_curves_grid_shift_{shift}_Kbins_{K_bins}.png'), dpi=300)
        plt.show()
        plt.close(fig)

        with open(os.path.join(dir_path, f'plot_data_shift_{shift}_Kbins_{K_bins}.pkl'), 'wb') as f_pkl:
            pickle.dump({
                'x_grid': x_grid,
                'results': results,
                'scatter_df': scatter_df,
                'y_rmse_data': results[['K_bins', 'rY', 'method', 'Y_RMSE']].copy(),
                'theta_oracle': theta_oracle,
                'sigma_u2': sigma_u2,
                'sigma_eps2': sigma_eps2,
                'K_bins': K_bins,
                'lidar_path': lidar_path
            }, f_pkl)

        all_results.append(results)

# ------------------ Aggregated summaries across K_bins ------------------
results_all = pd.concat(all_results, ignore_index=True)

summary_all = (results_all.groupby(['K_bins','rY','method'])
                       .θ_RMSE.agg(['mean','std'])
                       .reset_index())
summary_all.to_csv(os.path.join(dir_path, f'theta_rmse_summary_shift_{shift}_Kbins_sweep.csv'), index=False)

summary_Y_all = (results_all.groupby(['K_bins','rY','method'])
                         .Y_RMSE.agg(['mean','std'])
                         .reset_index())
summary_Y_all.to_csv(os.path.join(dir_path, f'Y_rmse_summary_shift_{shift}_Kbins_sweep.csv'), index=False)

print("Done.")