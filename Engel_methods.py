import numpy as np
import math
import importlib
from jax import numpy as jnp
from sklearn.metrics.pairwise import euclidean_distances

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
        'npl_HMC_imp_M'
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

# def npl_fit(seed, W, Y, sigma_u2, sigma_eps2,sigma_x2,mu_x, initial_param):
#   data = np.column_stack((np.log(W), Y))
#   npl_class = get_npl_class('npl_HMC_classical_imp')
#   npl_ = npl_class(data, B = 100, m=1, num_pseudos = 3, c = 0.001, T = 100, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), scale_x = math.sqrt(sigma_x2), loc_x = mu_x, func = quad_fun, scale_eps = math.sqrt(sigma_eps2), initial_param = initial_param)
# #   npl_class = get_npl_class('npl_joint_classical')
# #   npl_ = npl_class(data, B = 100, m=1, c = 1, T = 100, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), scale_x = math.sqrt(sigma_x2), loc_x = mu_x, func = quad_fun, scale_eps = math.sqrt(sigma_eps2), initial_param = initial_param)
#   npl_.draw_samples()
#   sample = npl_.sample
#   sample = sample.reshape((100, 3))
#   return np.mean(sample,axis=0)

def npl_fit(seed, W, Y, sigma_u2, sigma_eps2, sigma_x2, mu_x, initial_param,
            return_draws=False):
    """
    Fit NPL and either return posterior draws of (theta0,theta1,theta2) or their mean.
    """
    data = np.column_stack((np.log(W), Y))
    npl_class = get_npl_class('npl_HMC_classical_imp_real')
    npl_ = npl_class(data, B = 100, m=1, num_pseudos = 3, c = 0.0001, T = 100, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), scale_x = math.sqrt(sigma_x2), loc_x = mu_x, func = quad_fun, scale_eps = math.sqrt(sigma_eps2), initial_param = initial_param)
#   npl_class = get_npl_class('npl_joint_classical')
#   npl_ = npl_class(data, B = 100, m=1, c = 1, T = 100, seed = seed, lx=-1, ly=-1, prior=math.sqrt(sigma_u2), scale_x = math.sqrt(sigma_x2), loc_x = mu_x, func = quad_fun, scale_eps = math.sqrt(sigma_eps2), initial_param = initial_param)
    npl_.draw_samples()
    sample = npl_.sample.reshape((100, 3))  # S × 3 draws of theta
    return sample if return_draws else np.mean(sample, axis=0)

def latent_log_income_params(W_obs, reliability=0.80):
    if not (0 < reliability < 1):
        raise ValueError("reliability must lie in (0,1)")

    lnW      = np.log(W_obs)
    s2_w     = np.var(lnW, ddof=1)          # unbiased sample variance
    sigma_x2 = reliability * s2_w
    sigma_u2 = (1.0 - reliability) * s2_w
    mu_x     = lnW.mean()

    return sigma_u2, sigma_x2, mu_x

def simex_quadratic(lnW, Y, W, sigma_u2, B=200, lambdas=(0.5, 1.0, 1.5, 2.0)):
    coefs_lambda = []
    for lam in lambdas:
        beta = []
        sd = np.sqrt(lam * sigma_u2)                     # scalar sd on log-scale
        for _ in range(B):
            lnW_sim = lnW + np.random.normal(loc=0.0, scale=sd, size=len(lnW))
            Xmat    = np.column_stack([np.ones_like(lnW_sim), lnW_sim, lnW_sim**2])
            beta.append(np.linalg.lstsq(Xmat, Y, rcond=None)[0])
        coefs_lambda.append(np.mean(beta, axis=0))
    coefs_lambda = np.array(coefs_lambda)
    t = np.array(lambdas) + 1.0
    theta_simex = [np.polyval(np.polyfit(t, coefs_lambda[:, j], 2), 0.0) for j in range(3)]
    return np.array(theta_simex)


def simex_quadratic_bootstrap(lnW, Y, rho, B_boot=400, B_lambda=60,
                              lambdas=(0.5, 1.0, 1.5, 2.0), seed=0):
    """
    Bootstrap uncertainty for SIMEX under log-classical error.
    For each bootstrap sample, recompute sigma_u2=(1-rho)*Var(lnW_b) and run SIMEX.
    Returns an array of shape (B_boot, 3) with (theta0,theta1,theta2) draws.
    """
    rng = np.random.default_rng(seed)
    n = len(lnW)
    theta_draws = []
    for _ in range(B_boot):
        idx = rng.integers(0, n, size=n)         # row bootstrap
        lnW_b, Y_b = lnW[idx], Y[idx]
        s2_w_b = np.var(lnW_b, ddof=1)
        sigma_u2_b = (1.0 - rho) * s2_w_b
        theta_b = simex_quadratic(lnW_b, Y_b, W=None,
                                  sigma_u2=sigma_u2_b, B=B_lambda,
                                  lambdas=lambdas)
        theta_draws.append(theta_b)
    return np.vstack(theta_draws)


def predict_EY_given_W(theta, W_vec, sigma_u2, mu_x, sigma_x2, S=3000):
    """
    Approximate  E[g(theta, X) | W]  where ln W = ln X + N,
    ln X ~ N(mu_x, sigma_x2),  N ~ N(0, sigma_u2).
    Uses Monte-Carlo draws for each W.
    """
    lnW      = np.log(W_vec)
    prec_x   = 1.0 / sigma_x2
    prec_u   = 1.0 / sigma_u2
    post_var = 1.0 / (prec_x + prec_u)                      # scalar
    post_sd  = np.sqrt(post_var)
    post_mean = post_var * (prec_x * mu_x + prec_u * lnW)   # vector
    # S × n draws of ln X
    lnX_draws = np.random.normal(post_mean, post_sd, size=(S, len(W_vec)))
    # Evaluate quadratic Engel curve at each draw
    g_vals = theta[0] + theta[1] * lnX_draws + theta[2] * lnX_draws**2
    return g_vals.mean(axis=0)                 # length n

def mmd2_unbiased(X, Y, gamma):
    """
    Unbiased MMD² between two samples X (n×d) and Y (m×d)
    with Gaussian kernel k(u,v)=exp(-γ‖u-v‖²).
    """
    Kxx = np.exp(-gamma * euclidean_distances(X, squared=True))
    Kyy = np.exp(-gamma * euclidean_distances(Y, squared=True))
    Kxy = np.exp(-gamma * euclidean_distances(X, Y, squared=True))
    n, m = X.shape[0], Y.shape[0]
    np.fill_diagonal(Kxx, 0)         # unbiased
    np.fill_diagonal(Kyy, 0)
    term_x  = Kxx.sum() / (n*(n-1))
    term_y  = Kyy.sum() / (m*(m-1))
    term_xy = Kxy.mean()
    return term_x + term_y - 2*term_xy

def make_mmd_storer(W_tr, Y_tr, W_te, Y_te, mmd_dict):

    stdW_tr   = (W_tr - W_tr.mean()) / W_tr.std()
    train_pairs = np.column_stack([stdW_tr, Y_tr])
    gamma      = 1.0 / np.median(euclidean_distances(train_pairs,
                                                     squared=True))
    # ---------- define and return the closure --------------------------
    def store_mmd(name, y_pred):
        stdW_te = (W_te - W_tr.mean()) / W_tr.std()
        XY_obs  = np.column_stack([stdW_te, Y_te])
        XY_sim  = np.column_stack([stdW_te, y_pred])
        mmd_val = mmd2_unbiased(XY_obs, XY_sim, gamma)
        mmd_dict[name].append(mmd_val)

    return store_mmd


