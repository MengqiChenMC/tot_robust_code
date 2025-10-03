import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import importlib
from jax import numpy as jnp
from sklearn.metrics.pairwise import euclidean_distances
from linearmodels.iv import IV2SLS
import math,functools, random,importlib

def get_npl_class(method: str):

    ALLOWED_MODULES = {
        'npl_separate',
        'npl_joint',
        'npl_model_based',
        'npl_joint_wprior',
        'npl_MH',
        'npl_MH_sampler',
        'npl_HMC_sampler',
        'npl_HMC',
        'npl_HMC_classical',
        'npl_joint_classical',
        'npl_HMC_imp',
        'npl_HMC_imp_real',
        'npl_HMC_classical_imp',
        'npl_HMC_classical_imp_real',
        'npl_HMC_imp_M',
        'npl_separate_real'
    }
    if method not in ALLOWED_MODULES:
        raise ValueError(f"Method '{method}' is not supported. Choose one of: {ALLOWED_MODULES}.")
    try:
        module = importlib.import_module(method)
        npl_class = module.npl
        return npl_class
    except ImportError as exc:
        raise ImportError(f"Could not import module '{method}'.") from exc
    except AttributeError as exc:
        raise ImportError(f"Module '{method}' does not define an 'npl' class.") from exc

def quad_fun(theta,x):
    return theta[0] + theta[1]*x + theta[2]*x**2

def sig_fun(theta, x):
    return jnp.divide(theta[0],(1+jnp.exp(-theta[1]*(x-theta[2]))))


def simex_berkson(W, Y, sigma_u2, lambdas=(0.5, 1, 1.5), B=40, ridge=1e-8):
    """
    Berkson SIMEX using safe quadratic OLS (fit_ols_W).
    """
    coefs_lam = []
    for lam in lambdas:
        betas = []
        for _ in range(B):
            # total Berkson variance should be (1 + lam) * sigma_u2
            X_star = W + np.random.normal(scale=np.sqrt((1.0 + lam) * sigma_u2),
                                          size=len(W))
            betas.append(fit_ols_W(X_star, Y, ridge=ridge))
        coefs_lam.append(np.mean(betas, axis=0))
    coefs_lam = np.vstack(coefs_lam)
    t = np.array(lambdas) + 1.0
    theta = [np.polyval(np.polyfit(t, coefs_lam[:, j], 2), 0.0) for j in range(3)]
    return np.asarray(theta)

def sigma_estimates(W, X, Y,theta_oracle):
    ln_sig_u2 = np.var(X-W, ddof=1)
    eps = Y - quad_fun(theta_oracle, X)
    sigma_eps2 = eps.var(ddof=1)
    return ln_sig_u2, sigma_eps2

def fit_ols_W(W, Y, ridge=1e-8):
    """
    OLS (quadratic) with two safety nets:
      1. drop any obs. containing nan/inf;
      2. if lstsq fails, solve (XᵀX+λI)β = Xᵀy instead (λ≪1).
    """
    ok   = np.isfinite(W) & np.isfinite(Y)
    W, Y = W[ok], Y[ok]

    Xmat = np.column_stack([np.ones_like(W), W, W**2])

    try:                                # usual fast path
        return np.linalg.lstsq(Xmat, Y, rcond=None)[0]
    except np.linalg.LinAlgError:       # rare overflow / degeneracy
        XtX = Xmat.T @ Xmat + ridge * np.eye(3)
        Xty = Xmat.T @ Y
        return np.linalg.solve(XtX, Xty)


# ------------------------------------------------------------------
# numerically safe IV-2SLS  (Berkson CAS curve)
# ------------------------------------------------------------------
from linearmodels.iv import IV2SLS
import numpy as np

def fit_iv(W, Y, ridge=1e-8):
    """
    2-stage least-squares with instruments Z₁=W³, Z₂=(W-Ȳ)².

    • Removes rows with NaN/Inf created by contamination.  
    • If fewer than 3 rows survive ➔ returns a vector of NaNs.  
    • Adds a tiny ridge penalty to avoid singular matrices in the 1st
      stage if the design is still ill-conditioned.
    """
    Z1, Z2 = W**3, (W - W.mean())**2
    mask   = np.isfinite(W) & np.isfinite(Y) & np.isfinite(Z1) & np.isfinite(Z2)
    if mask.sum() < 3:
        return np.array([np.nan, np.nan, np.nan])

    Wc, Yc, Z1c, Z2c = W[mask], Y[mask], Z1[mask], Z2[mask]

    exog  = np.ones(len(Wc))
    endog = np.column_stack([Wc, Wc**2])
    instr = np.column_stack([Z1c, Z2c])
    
    # linearmodels can still crash if X'Z(Z'Z)⁻¹Z'X is tiny → add ridge
    try:
        res = IV2SLS(Yc, exog=exog, endog=endog, instruments=instr).fit()
        return res.params.values
    except np.linalg.LinAlgError:
        # fall back to OLS on the cleaned data if IV collapses
        return fit_ols_W(Wc, Yc)


def fit_simex(W, Y, sigma_u2):
    return simex_berkson(W, Y, sigma_u2)

def npl_fit(seed, W, Y, sigma_u2, sigma_eps2, initial_param):
  data = np.column_stack((W, Y))
  npl_class = get_npl_class('npl_HMC_imp_real')
  npl_ = npl_class(data, B = 100, m=1, num_pseudos = 3, c = 0.0001, T = 100, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), func = quad_fun, scale_eps = math.sqrt(sigma_eps2), initial_param = initial_param)
#   npl_class = get_npl_class('npl_separate_real')
#   npl_ = npl_class(data, B = 100, m=1, c = 0.0001, T = 100, p = 3, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), scale_eps = math.sqrt(sigma_eps2), me_type='berkson')
  npl_.draw_samples()
  sample = npl_.sample
  sample = sample.reshape((100, 3))
  return np.mean(sample,axis=0)

def make_npl_wrapper(seed, sigma_u2_true, sigma_eps2_true):
    """
    Returns a callable _npl(W, Y) that uses the pre-computed “true”
    σ̂ᵤ² and σ̂_ε² in every call.
    """
    def _npl(W, Y):
        init_theta = np.append(fit_ols_W(W, Y), sigma_eps2_true)
        return npl_fit(seed=seed,
                       W=W, Y=Y,
                       sigma_u2=sigma_u2_true,
                       sigma_eps2=sigma_eps2_true,
                       initial_param=init_theta)
    return _npl


# --- replace the function header ---------------------------------
def evaluate_methods(W, X, Y, estimators, theta_oracle, cont_idx=None):
# -----------------------------------------------------------------

    sigma_u2_now, _ = sigma_estimates(W, X, Y, theta_oracle)      # keep for SIMEX
    out = []
    for name, fitfun in estimators.items():
        # update SIMEX’s σu² if data changed
        theta = (fitfun.func(W, Y, sigma_u2_now)                  # SIMEX
                 if name == 'SIMEX' else
                 fitfun(W, Y))                                    # all others

        # ---- θ normalised-MSE -----------------------------------
        mse_theta  = ((theta - theta_oracle) ** 2).mean()
        norm_theta_oracle = (theta_oracle ** 2).mean()      # sum(θᵢ²)/n
        nmse_theta = mse_theta / norm_theta_oracle

        # ----------------------------------------------------------

        # ---- prediction error on *clean* Y using true X ----------
        yhat = quad_fun(theta, X)
        if cont_idx is not None and len(cont_idx):
            mask = np.ones_like(Y, dtype=bool)
            mask[cont_idx] = False
            rmse_pred = np.sqrt(((Y[mask] - yhat[mask]) ** 2).mean())
        else:
            rmse_pred = np.sqrt(((Y - yhat) ** 2).mean())
        # ----------------------------------------------------------

        out.append((name, *theta, nmse_theta, rmse_pred))

    return pd.DataFrame(out,
                        columns=['method', 'θ0', 'θ1', 'θ2',
                                 'θ_RMSE', 'Y_RMSE'])      # keep col-name unchanged
