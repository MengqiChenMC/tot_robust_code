import numpy as np

import itertools

import jax
from jax import numpy as jnp
from jax import vmap, value_and_grad, jit
#from jax.config import config
from jax.example_libraries import optimizers

import scipy.spatial.distance as distance

from scipy.stats import dirichlet, multivariate_normal, multivariate_t, norm

from gaussian_kernel import *
from HMC_class_alter import HMC_alter, HMC_alter_sig4
# NPL class
class npl():
    """This class contains functions to perform NPL inference for any of the models in models.py.
    The user supplies parameters:
        data: Data set
        B: number of bootstrap iterations
        m: number of points sampled from P_\theta at each optim. iteration
        c: concentration parameter of Dirichlet Process
        T: truncation limit for DP
        p: number of unknown parameters
        lx: lengthscale of gaussian kernel for X: set -1 to get the median heuristic
        ly: lengthscale of gaussian kernel for Y: set -1 to get the median heuristic
        seed: random seed for Dirichlet weights
        prior: prior value for measurement error std
    """

    def __init__(self, data, B, m, num_pseudos, c, T, seed, lx, ly, prior, func, scale_eps, initial_param):
        self.B = int(B)
        self.m = m
        self.num_pseudos = num_pseudos
        self.T = int(T)  # truncation limit for DP sample approximation
        self.c = c  # DP concentration parameter
        self.data = data
        self.n = len(self.data[:, 0])  # number of observations
        self.seed = seed

        self.p = 4  # number of unknown parameters
        self.lx = lx
        self.ly = ly
        if self.lx == -1:
            self.lx = np.sqrt((1 / 2) * np.median(distance.cdist(self.data[:, 0].reshape((self.n, 1)),
                                                                 self.data[:, 0].reshape((self.n, 1)),
                                                                 'sqeuclidean')))
        if self.ly == -1:
            self.ly = np.sqrt((1 / 2) * np.median(distance.cdist(self.data[:, 1].reshape((self.n, 1)),
                                                                 self.data[:, 1].reshape((self.n, 1)),
                                                                 'sqeuclidean')))
        self.prior = prior
        # Check the unique values of w to get number of groups / values and sizes
        _, idx, self.group_sizes = np.unique(self.data[:, 0], return_counts=True, return_index=True)
        self.w_groups = self.data[np.sort(idx), 0]
        self.num_groups = len(self.w_groups)
        self.max_group_size = int(self.group_sizes.max())  # maximum group size across all groups
        self.y_empirical = {w: self.data[self.data[:, 0] == w, 1] for w in self.w_groups}  # empirical Y distribution
        self.func = func
        self.scale_eps = scale_eps
        self.generator = np.random.default_rng(seed=self.seed)
        self.initial_param = initial_param
        self.p = len(self.initial_param)  # keep parameter dimension consistent

    @staticmethod
    def _normalise(arr):
        """Scale *arr* so that it sums to one (no‑op if the sum is zero)."""
        # ---- NumPy path (outside jit) ------------------------------------
        if isinstance(arr, np.ndarray):
            s = arr.sum(axis=-1, keepdims=True)
            s[s == 0] = 1.0
            return arr / s
        # ---- JAX path -----------------------------------------------------
        s = arr.sum()
        s_safe = jnp.where(s == 0, 1.0, s)  # avoid division by zero
        return arr / s_safe

    def draw_single_sample(self, weights, x_tilde, y_tilde, key):
        """Draw a single bootstrap sample and minimise the MMD"""
        theta_j = self.minimise_MMD(self.data, weights, x_tilde, y_tilde, key)
        return theta_j

    def loss(self, rng, theta, D, xsample):
        """MMD‑based loss for the Gaussian model"""
        var_eps = self.scale_eps**2
        N = len(xsample)
        y = jax.random.multivariate_normal(rng, self.func(theta, xsample), var_eps * jnp.eye(N))
        kyy = k_jax(xsample, y, xsample, y, self.lx, self.ly)
        kxy = k_jax(xsample, y, D[:, 0], D[:, 1], self.lx, self.ly)
        diag = jnp.diag_indices_from(kyy)
        kyy = kyy.at[diag].set(jnp.repeat(0, N))
        K = (jnp.sum(kyy) / (N * (N - 1))) - (2 * jnp.sum(kxy) / (N * N))
        return K

    def draw_samples(self):
        """Draw B bootstrap samples from the non‑parametric posterior"""
        padded_len = self.T + self.max_group_size * self.num_pseudos
        weights = np.zeros((self.B, self.num_groups, padded_len))
        for i in range(self.num_groups):
            gsize = self.group_sizes[i]
            dir_params = np.concatenate([(self.c / self.T) * np.ones(self.T), np.ones(gsize * self.num_pseudos)])
            w_i = dirichlet.rvs(dir_params, size=(self.B,), random_state=self.generator)
            weights[:, i, : self.T + gsize * self.num_pseudos] = w_i
                        # normalise each bootstrap row (NumPy, so no tracer issues)
            row_sums = weights[:, i, :].sum(axis=1, keepdims=True)
            row_sums[row_sums == 0] = 1.0
            weights[:, i, :] /= row_sums

        key = jax.random.PRNGKey(self.seed)
        if self.prior == 100:
            x_tilde = multivariate_t.rvs(df=2,
                                         loc=self.w_groups,
                                         size=(self.B, self.T),
                                         random_state=self.seed)
        else:
            x_tilde = multivariate_normal.rvs(mean=self.w_groups,
                                              cov=(self.prior ** 2) * np.eye(self.num_groups),
                                              size=(self.B, self.T),
                                              random_state=self.generator)

        # Monte‑Carlo average for y_tilde
        num_mc = 50
        y_tilde_acc = np.zeros((self.B, self.T, self.num_groups))
        for _ in range(num_mc):
            theta_s = np.random.normal(loc=self.initial_param[:-1], scale=0.8, size=len(self.initial_param[:-1]))
            y_tmp = norm.rvs(loc=self.func(theta_s, x_tilde.flatten()),
                             scale=self.scale_eps,
                             random_state=self.generator)
            y_tilde_acc += y_tmp.reshape(self.B, self.T, self.num_groups)
        y_tilde = y_tilde_acc / num_mc

        key, *subkeys = jax.random.split(key, num=self.B + 1)
        samples = vmap(self.draw_single_sample, in_axes=(0, 0, 0, 0))(weights,
                                                                      x_tilde,
                                                                      y_tilde,
                                                                      jnp.array(subkeys))
        self.sample = np.array(samples)

    def minimise_MMD(self, data, weights, x_tilde, y_tilde, key, Nstep=700, eta=0.01):
        key, subkey, key1, key2 = jax.random.split(key, 4)
        jax.config.update("jax_enable_x64", True)

        def obj_fun(theta, Ds, xs, rng):
            return self.loss(rng, theta, Ds, xs)

        opt_init, opt_update, get_params = optimizers.adam(step_size=eta)
        grad_fn = jit(value_and_grad(obj_fun, argnums=0))

        def step_fun(it, opt_state, Ds, xs, rng):
            val, grad = grad_fn(get_params(opt_state), Ds, xs, rng)
            return val, opt_update(it, grad, opt_state)


        def take_sample(w_all, x_tilde_all, y_tilde_all, y_vec, rng):
            HMC_cls = HMC_alter_sig4 if self.func.__name__ == "sig4_fun" else HMC_alter
            hmc = HMC_cls(
                [self.data[:,0]],
                [self.data[:,1]],
                self.func,
                self.scale_eps,
                self.prior,
                self.initial_param[:-1],
                1
            )
            X_pseudo_all, _, self.MH_sample = hmc.sample(10000, 5000, num_pseudos=self.num_pseudos,seed=self.seed)
            # Flatten to 1‑D (expected by downstream code)
            X_pseudo_all = jnp.ravel(X_pseudo_all)
            # Pointer indices into empirical & pseudo arrays
            emp_ptr = 0
            pseudo_ptr = 0
            D_parts, xs_parts = [], []
            rng, *grp_keys = jax.random.split(rng, self.num_groups + 1)

            for g in range(self.num_groups):
                gsize = int(self.group_sizes[g])
                # slice the pseudo draws for this group
                x_pseudo_g = X_pseudo_all[pseudo_ptr: pseudo_ptr + gsize * self.num_pseudos]
                pseudo_ptr += gsize * self.num_pseudos

                w = w_all[g, : self.T + gsize * self.num_pseudos]
                w = self._normalise(w)

                y_emp_g = y_vec[emp_ptr: emp_ptr + gsize]
                emp_ptr += gsize
                y_pseudo_g = jnp.repeat(y_emp_g, self.num_pseudos)

                x_pool = jnp.concatenate([x_tilde_all[:, g], x_pseudo_g])
                y_pool = jnp.concatenate([y_tilde_all[:, g], y_pseudo_g])

                k1, k2, _ = jax.random.split(grp_keys[g], 3)
                inds1 = jax.random.choice(k1, a=len(x_pool),
                                          shape=(gsize, self.m), p=w)
                inds2 = jax.random.choice(k2, a=len(x_pool),
                                          shape=(gsize, self.m), p=w)

                x1 = x_pool[inds1]
                x2 = x_pool[inds2]
                y_samp = y_pool[inds1]

                D_g = jnp.column_stack((x1.flatten(), y_samp.flatten()))
                xs_parts.append(x2.flatten())
                D_parts.append(D_g)

            D = jnp.concatenate(D_parts, 0)
            xs = jnp.concatenate(xs_parts, 0)
            return D, xs

        # ------------------------------------------------------------------
        params0 = self.initial_param
        opt_state = opt_init(params0)
        best_theta = get_params(opt_state)
        best_loss = 1.0e12

        DataSet, xsample = take_sample(weights, x_tilde, y_tilde, self.data[:, 1], key1)
        key2, *rng_seq = jax.random.split(key2, Nstep + 1)
        for i in range(Nstep):
            val, opt_state = step_fun(i, opt_state, DataSet, xsample, rng_seq[i])
            upd = val < best_loss

            def update(args):
                v, _, __, st = args
                return v, get_params(st)

            best_loss, best_theta = jax.lax.cond(upd,
                                                  update,
                                                  lambda a: (a[1], a[2]),
                                                  (val, best_loss, best_theta, opt_state))

        return jnp.array([best_theta[:-1]])
