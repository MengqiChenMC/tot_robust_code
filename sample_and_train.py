import numpy as np
from jax import numpy as jnp
import jax
from itertools import product
from math import exp
import scipy.stats as stats
from scipy.optimize import curve_fit
import importlib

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
        'npl_separate_classical',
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

def add_contamination(scale_eps, n, repetition, contaminated_ratio, contaminated_level, gen):
    eps = stats.norm.rvs(loc=0, scale=scale_eps, size=(n*repetition,), random_state=gen) # Outcome variable (Y) error

    if contaminated_ratio>0:
        if contaminated_level == 100:
            outliers = stats.beta.rvs(2, 5, size=int(n * repetition * contaminated_ratio), random_state=gen) * scale_eps
        else:
            outliers  = stats.norm.rvs(loc=0, scale=scale_eps*contaminated_level, size=(int(n*repetition*contaminated_ratio),), random_state=gen)
        positions = gen.choice(range(n*repetition),size  = (int(n*repetition*contaminated_ratio)), replace=False)
        eps[positions] = outliers

    return eps

def sample_X_clean_Y_berkson(n, repetition, loc_x, scale_x, scale_nu, theta, func, w_dist, gen):

    if w_dist == 'normal':
        w = stats.norm.rvs(loc=loc_x, scale=scale_x, size=(n,), random_state=gen)  # covariates with Berkson ME
    elif w_dist == 'uniform':
        w = stats.uniform.rvs(loc=-scale_x, scale=2*scale_x, size=(n,), random_state=gen)
    else:
        raise ValueError(f"Unrecognised w_dist: {w_dist}")

    w = np.repeat(w, repetition)
    nu = stats.norm.rvs(loc=0, scale=scale_nu, size=(n*repetition,), random_state=gen) # ME
    #print("nu={}".format(nu))
    x = w + nu # True covariates
    clean_Y = func(theta,x) # True Y
    return w, x, clean_Y

def sample_X_clean_Y_classical(n, repetition, loc_x, scale_x, scale_nu, theta, func, x_dist, gen):

    if x_dist == 'normal':
        x = stats.norm.rvs(loc=loc_x, scale=scale_x, size=(n,), random_state=gen)  # covariates with Berkson ME
    elif x_dist == 'uniform':
        x = stats.uniform.rvs(loc=-scale_x, scale=2*scale_x, size=(n,), random_state=gen)
    else:
        raise ValueError(f"Unrecognised w_dist: {x_dist}")

    x = np.repeat(x, repetition)
    nu = stats.norm.rvs(loc=0, scale=scale_nu, size=(n*repetition,), random_state=gen) # ME
    #print("nu={}".format(nu))
    w = x + nu # True covariates
    clean_Y = func(theta,x) # True Y
    return w, x, clean_Y

def sample_observed_data_(ME_type, n, repetition, loc_x, scale_x, scale_nu, scale_eps, theta, seed, func, contaminated_ratio, contaminated_level, w_x_dist):
    """Function to sample observations with Berkson measurement error."""
    gen = np.random.default_rng(seed=seed)
    if ME_type == "berkson":
        w, x, clean_Y = sample_X_clean_Y_berkson(n, repetition, loc_x, scale_x, scale_nu, theta, func, w_x_dist, gen)
    elif ME_type == "classical":
        w, x, clean_Y = sample_X_clean_Y_classical(n, repetition, loc_x, scale_x, scale_nu, theta, func, w_x_dist, gen)
    else:
        raise ValueError(f"Unrecognised ME_type: {ME_type}")
    eps = add_contamination(scale_eps, n, repetition, contaminated_ratio, contaminated_level, gen)
    Y = clean_Y + eps
    data = np.zeros((n*repetition,2))
    data[:,0] = w
    data[:,1] = Y
    # return observed data (with ME) and the true covariates x
    return data, x

def get_naive_estimator(data, func, seed):

    def create_wrapper(func):
        # This inner function will be returned by the wrapper and used by curve_fit
        def wrapper(x, *theta):
            return func(jnp.array(theta), x)
        return wrapper

    wrapped_func = create_wrapper(func)
    initial_guess = jnp.zeros(3)
    try:
        ls_estimator, _ = curve_fit(wrapped_func, xdata=data[:,0], ydata=data[:,1], p0=initial_guess)
        ls_y_error_estimator = -np.var(data[:,1]- func(ls_estimator,data[:,0]),ddof=1)
    except Exception as e:
        # Handle the exception and return the initial guess if curve_fit fails
        param_range = (jnp.array([0., 0.,0., -10.]), jnp.array([3., 3., 3., -2.]))
        lower, upper = param_range
        subkey = jax.random.PRNGKey(seed)
        random_param = jax.random.uniform(subkey, minval=lower, maxval=upper, shape=(4,))
        ls_estimator = random_param[0:3]
        ls_y_error_estimator = random_param[3]

    return ls_estimator, ls_y_error_estimator

# ------------------------------------------------------------------
# SIMEX (classical) – same signature & return-type as get_naive_estimator
# ------------------------------------------------------------------
def get_simex_estimator(data, func, seed,
                        lambdas=(0.5, 1.0, 1.5), B=40):
    
    rng      = np.random.default_rng(seed)
    W, Y     = data[:, 0], data[:, 1]
    n        = len(W)

    # ---------- helper for curve_fit ---------------------------------
    def wrap(f):
        def inner(x, *theta):
            return f(jnp.array(theta), x)
        return inner
    wrapped   = wrap(func)
    init_theta = jnp.zeros(3)

    # ---------- (1) rough σ̂_u² from sample variance of W -------------
    #   (user may swap in a better estimate if available)
    sigma_u2_hat = W.var(ddof=1) * 0.05        # heuristic 5 % of var(W)

    # ---------- (2) SIMEX loop ---------------------------------------
    coef_by_lam = []
    for lam in lambdas:
        thetas = []
        for _ in range(B):
            W_noisy = W + rng.normal(scale=np.sqrt(lam * sigma_u2_hat),
                                     size=n)
            try:
                theta, _ = curve_fit(wrapped, W_noisy, Y, p0=init_theta)
            except Exception:
                theta = init_theta
            thetas.append(theta)
        coef_by_lam.append(np.mean(thetas, axis=0))
    coef_by_lam = np.asarray(coef_by_lam)      # shape (|λ|, 3)

    # ---------- (3) quadratic extrapolation to λ = −1 ----------------
    t = np.asarray(lambdas) + 1.0              # points where we fitted
    theta_simex = []
    for j in range(3):
        a2, a1, a0 = np.polyfit(t, coef_by_lam[:, j], 2)
        theta_simex.append(np.polyval([a2, a1, a0], 0.0))   # λ = −1 ⇒ t = 0
    theta_simex = np.asarray(theta_simex)

    # ---------- (4) error-variance estimate --------------------------
    y_error_est = -np.var(Y - func(theta_simex, W), ddof=1)

    return theta_simex, y_error_est

def train_(params):

    ME_type, seed, method, n, repetition, loc_x, scale_x, prior_coef ,scale_nu,scale_eps, B, m, num_psuedo, c, T, contaminated_ratio, contaminated_level, w_x_dist, theta_star, func = params
    #seed = 13
    seed = int(seed)
    data, x = sample_observed_data_(ME_type, int(n), int(repetition), loc_x, scale_x, scale_nu, scale_eps, theta_star, seed, func, contaminated_ratio, contaminated_level, w_x_dist)
    prior = scale_nu * prior_coef if prior_coef != 100 else prior_coef
    ls_estimator, ls_y_error_estimator = get_naive_estimator(data, func, seed)
    mse = sum(np.asarray((ls_estimator - theta_star)**2))
    initial_param = np.append(ls_estimator,ls_y_error_estimator)
    #initial_param = np.append(theta_star,ls_y_error_estimator)

    npl_class = get_npl_class(method)

    if ME_type == 'classical':
        if "imp" in method:
            npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
        else:
            npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
    elif ME_type == 'berkson':
        if "imp" in method:
            npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
        else:
            npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
    else:
        raise ValueError(f"Unrecognised ME_type: {ME_type}")
    npl_.draw_samples()
    sample = npl_.sample

    if 'HMC' in method:
        MH_sample = npl_.MH_sample
        MH_sample = np.array(MH_sample)
        # Calculate the mean of each column (i.e., the mean of each component of theta)
        MH_estimator = np.mean(MH_sample, axis=0)
        MH_mse = sum(np.asarray((MH_estimator - theta_star)**2))
    else:
        MH_mse = 0

    return sample, data, x, mse, MH_mse

def train_with_data(params):

    ME_type, seed, method, n, repetition, loc_x, scale_x, prior_coef ,scale_nu,scale_eps, B, m, num_psuedo, c, T, contaminated_ratio, contaminated_level, w_x_dist, theta_star, func, data, x = params
    #seed = 13
    seed = int(seed)
    #data, x = sample_observed_data_(ME_type, int(n), int(repetition), loc_x, scale_x, scale_nu, scale_eps, theta_star, seed, func, contaminated_ratio, contaminated_level, w_x_dist)
    prior = scale_nu * prior_coef if prior_coef != 100 else prior_coef
    ls_estimator, ls_y_error_estimator = get_naive_estimator(data, func, seed)
    mse = sum(np.asarray((ls_estimator - theta_star)**2))
    initial_param = np.append(ls_estimator,ls_y_error_estimator)
    #initial_param = np.append(theta_star,ls_y_error_estimator)

    npl_class = get_npl_class(method)

    if ME_type == 'classical':
        if "imp" in method:
            npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
        else:
            npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
    elif ME_type == 'berkson':
        if "imp" in method:
            npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
        else:
            npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
    else:
        raise ValueError(f"Unrecognised ME_type: {ME_type}")
    npl_.draw_samples()
    sample = npl_.sample

    if 'HMC' in method:
        MH_sample = npl_.MH_sample
        MH_sample = np.array(MH_sample)
        # Calculate the mean of each column (i.e., the mean of each component of theta)
        MH_estimator = np.mean(MH_sample, axis=0)
        MH_mse = sum(np.asarray((MH_estimator - theta_star)**2))
    else:
        MH_mse = 0

    return sample, data, x, mse, MH_mse

# def train_with_data(params):

#     data, ME_type, seed, method, loc_x, scale_x, prior ,scale_eps, B, m, num_psuedo, c, T,theta_star, func = params
#     #seed = 13
#     seed = int(seed)
#     ls_estimator, ls_y_error_estimator = get_naive_estimator(data, func, seed)
#     initial_param = np.append(ls_estimator,ls_y_error_estimator)
#     #initial_param = np.append(theta_star,ls_y_error_estimator)
#     mse = sum(np.asarray((ls_estimator - theta_star)**2))

#     npl_class = get_npl_class(method)
#     if ME_type == 'classical':
#         if "imp" in method:
#             npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
#         else:
#             npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, scale_x = scale_x, loc_x = loc_x, func = func, scale_eps = scale_eps, initial_param = initial_param)
#     elif ME_type == 'berkson':
#         if "imp" in method:
#             npl_ = npl_class(data,int(B),int(m), int(num_psuedo), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
#         else:
#             npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
#     else:
#         raise ValueError(f"Unrecognised ME_type: {ME_type}")
#     npl_.draw_samples()
#     sample = npl_.sample

#     if 'HMC' in method:
#         MH_sample = npl_.MH_sample
#         MH_sample = np.array(MH_sample)
#         # Calculate the mean of each column (i.e., the mean of each component of theta)
#         MH_estimator = np.mean(MH_sample, axis=0)
#     else:
#         MH_estimator = [0,0,0]

#     if 'HMC' in method:
#         MH_sample = npl_.MH_sample
#         MH_sample = np.array(MH_sample)
#         # Calculate the mean of each column (i.e., the mean of each component of theta)
#         MH_estimator = np.mean(MH_sample, axis=0)
#         MH_mse = sum(np.asarray((MH_estimator - theta_star)**2))
#     else:
#         MH_mse = 0

#     return sample, mse, MH_mse

############ old tran_adverse function: outdated ############

# def train_adverse(params):

#     npl_classes = {
#     'separate': npl_separate,
#     'joint': npl_joint,
#     'model_based': npl_model_based,
#     'model_based_known_epsilon': npl_model_based_known_epsilon,
#     'npl_MH': npl_MH,
#     'npl_MH_sampler': npl_MH_sampler,
#     'npl_HMC_sampler': npl_HMC_sampler,
#     'npl_HMC':npl_HMC,
#     'npl_HMC_classical':npl_HMC_classical,
#     'npl_HMC_imp': npl_HMC_imp,
#     'npl_HMC_classical_imp': npl_HMC_classical_imp
#     }

#     worst_mse = {
#     "nls": float('-inf'),
#     "MH": float('-inf'),
#     "npl": float('-inf')
#     }

#     seed, method, n, repetition, loc_x, scale_x, prior_coef ,scale_nu,scale_eps, B, m, num_pseudo, c, T, contaminated_ratio, contaminated_level, w_dist, theta_star, func, N_realisations = params
#     #seed = 13
#     seed = int(seed)
#     gen = np.random.default_rng(seed=seed)

#     w, x, clean_Y = sample_X_clean_Y_berkson(n, repetition, loc_x, scale_x, scale_nu, theta_star, seed, func, w_dist, gen)
#     data = np.zeros((n*repetition,2))
#     data[:,0] = w

#     for i in range(N_realisations):
#         gen = np.random.default_rng(seed=int(seed+i))
#         eps = add_contamination(scale_eps, n, repetition, contaminated_ratio, contaminated_level, gen)
#         Y = clean_Y + eps
#         data[:,1] = Y
#         prior = scale_nu * prior_coef if prior_coef != 100 else prior_coef
#         ls_estimator, ls_y_error_estimator = get_naive_estimator(data, func, seed)
#         nls_mse = sum(np.asarray((ls_estimator - theta_star)**2))
#         initial_param = np.append(ls_estimator,ls_y_error_estimator)
#         #initial_param = np.append(theta_star,ls_y_error_estimator)

#         npl_class = npl_classes[method]
#         print("passing to npl")
#         if 'imp' in method:
#             npl_ = npl_class(data,int(B),int(m), int(num_pseudo), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
#         else:
#             npl_ = npl_class(data,int(B),int(m), c, T, seed, lx=-1, ly=-1, prior=prior, func = func, scale_eps = scale_eps, initial_param = initial_param)
#         npl_.draw_samples()
#         sample = npl_.sample
#         post_mean = np.mean(sample, axis=0)  # shape = (theta_len,)
#         npl_mse = np.sum((post_mean - theta_star)**2)

#         if 'HMC' in method:
#             MH_sample = npl_.MH_sample
#             MH_sample = np.array(MH_sample)
#             # Calculate the mean of each column (i.e., the mean of each component of theta)
#             MH_estimator = np.mean(MH_sample, axis=0)
#             MH_mse = sum(np.asarray((MH_estimator - theta_star)**2))
#         else:
#             MH_mse = 0

#         for mse_type, mse_value in [("nls", nls_mse), ("MH", MH_mse), ("npl", npl_mse)]:
#           if mse_value > worst_mse[mse_type]:
#               worst_mse[mse_type] = mse_value

#     return worst_mse