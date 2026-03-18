import numpy as np
import cmdstanpy
from cmdstanpy import CmdStanModel
import jax
import jax.numpy as jnp
import arviz as az
import matplotlib.pyplot as plt
import math

cmdstanpy.install_cmdstan()

def sig4_fun(theta, x):
    """4-parameter sigmoid: offset + amplitude * logistic(slope * (x - midpoint)).

    Parameterisation keeps the first 3 parameters identical to `sig_fun`:
      theta[0] = amplitude
      theta[1] = slope
      theta[2] = midpoint
      theta[3] = offset (new)
    """
    return theta[3] + jnp.divide(theta[0], (1.0 + jnp.exp(-theta[1] * (x - theta[2]))))

class HMC_alter:
    def __init__(self, W, Y, func, scale_eps, me_prior, initial_param, group_sizes):
        # W, Y: Observations organized by groups
        # func: function g(x, theta) (quad_fun or sig_fun)
        # scale_eps: Variance for p(Y | X, theta)
        # me_prior: Variance for p(X | W)
        # initial_param: Initial value for theta (3 components)
        # group_sizes: Size of each group

        # print('in new class 9!')
        self.func = func
        self.scale_eps = scale_eps
        self.me_prior = float(me_prior)
        self.scale_eps = float(scale_eps)
        self.group_sizes = int(group_sizes)
        self.initial_param = initial_param

        # Flatten W and Y
        self.W = np.concatenate(W)
        self.Y = np.concatenate(Y)
        self.N = len(self.W)
        self.num_groups = int(self.N // self.group_sizes)


        # Determine func_type based on func
        if func.__name__ == 'quad_fun':
            self.func_type = 1
        elif func.__name__ == 'sig_fun':
            self.func_type = 2
        elif func.__name__ == 'sin_fun':
            self.func_type = 3
        else:
            raise ValueError('Unsupported function. func must be quad_fun, sig_fun, or sin_fun.')

        # Prepare the Stan model code
        self.stan_file = 'hmc_model_berkson.stan'
        with open(self.stan_file, 'w') as f:
            f.write('''
              functions {
                  real quad_fun(vector theta, real x) {
                      return theta[1] + theta[2] * x + theta[3] * square(x);
                  }
                  real sig_fun(vector theta, real x) {
                      return theta[1] * inv_logit(theta[2] * (x - theta[3]));
                  }
                  real sin_fun(vector theta, real x) {
                      return theta[1] * exp(-theta[2] * x) * sin(theta[3] * x);
                  }
              }
              data {
                  int<lower=1> N;                 // total number of data points
                  vector[N] W;
                  vector[N] Y;
                  vector[3] initial_param;        // prior mean for theta
                  real<lower=0> me_prior;         // *sd* for X ~ N(W, me_prior)  (see note below)
                  real<lower=0> scale_eps;        // *sd* for Y ~ N(mu, scale_eps)
                  int<lower=1,upper=3> func_type; // 1: quad_fun, 2: sig_fun, 3: sin_fun
              }
              parameters {
                  vector[N] Z;
                  vector[3] theta;
              }
              transformed parameters {
                  vector[N] X = W + Z * me_prior;
                  vector[N] mu;
                  if (func_type == 1) {
                      for (n in 1:N) mu[n] = quad_fun(theta, X[n]);
                  } else if (func_type == 2) {
                      for (n in 1:N) mu[n] = sig_fun(theta, X[n]);
                  } else {
                      for (n in 1:N) mu[n] = sin_fun(theta, X[n]);
                  }
              }
              model {
                  // Priors
                  Z ~ normal(0, 1);
                  theta ~ normal(initial_param, 1);
                  // Vectorised likelihood
                  Y ~ normal(mu, scale_eps);
              }
              ''')
        self.model = CmdStanModel(stan_file=self.stan_file)

    def sample(self, T, B, num_pseudos, seed=None):
      """
      Run sampling with reproducible seeding.

      Parameters
      ----------
      T : int
          Total iterations per chain (warm-up + sampling).
      B : int
          Warm-up iterations per chain.
      num_pseudos : int
          Number of pseudo-draws to select from X_samples (0 => use posterior mean).
      seed : int or None
          Master seed for NumPy and Stan. If None, CmdStanPy chooses its own seed.
      """
      # Prepare data for Stan
      data = {
          'N': self.N,
          'W': self.W,
          'Y': self.Y,
          'initial_param': self.initial_param,
          'me_prior': self.me_prior,
          'scale_eps': self.scale_eps,
          'func_type': self.func_type
      }

      print("Data types being passed to CmdStan:")
      for k, v in data.items():
          print(f"{k}: {type(v)}")

      chains = 4
      samples_per_chain = T - B     # per chain
      warmup_per_chain  = B         # per chain

      # Reproducible RNG for any NumPy randomness you use below
      rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

      inits = [{'theta': np.asarray(self.initial_param, float),
                'Z': np.zeros(self.N, float)} for _ in range(chains)]

      chain_ids = list(range(1, chains + 1))

      # Run Stan with a fixed seed (if provided)
      fit = self.model.sample(
          data=data,
          chains=chains,
          chain_ids=chain_ids,
          iter_warmup=warmup_per_chain,
          iter_sampling=samples_per_chain,
          inits=inits,
          seed=seed 
      )
      self.fit = fit

      # Convert to arrays
      df = fit.draws_pd()
      theta_cols = ['theta[1]', 'theta[2]', 'theta[3]']
      X_cols = [f'X[{i}]' for i in range(1, self.N + 1)]

      theta_samples = df[theta_cols].values
      X_samples = df[X_cols].values

      # Pseudo-draw selection made reproducible via `rng`
      if num_pseudos == 0:
        X_pseudo = jnp.array(X_samples.mean(axis=0)).reshape(self.num_groups, self.group_sizes)
      else:
        n_draws = X_samples.shape[0]
        # choose a stride ~ n_draws / num_pseudos and make it co-prime with n_draws
        base_step = max(1, n_draws // max(1, num_pseudos))
        step = base_step
        # ensure step and n_draws are co-prime to avoid repeats when wrapping
        while step < n_draws and math.gcd(step, n_draws) != 1:
            step += 1
        if step >= n_draws:
            step = base_step  # fallback if we failed to find a co-prime step

        # different random offset per X_i so each row uses different indices
        offsets = rng.integers(0, n_draws, size=self.N)

        # build an index matrix of shape (N, num_pseudos) with well-spaced indices per X_i
        idx_mat = (offsets[:, None] + np.arange(num_pseudos)[None, :] * step) % n_draws  # (N, K)

        # gather: for each i, take X_samples[idx_mat[i, :], i]
        cols = np.arange(self.N)[:, None]                           # (N, 1)
        X_sel = X_samples[idx_mat, cols].reshape(self.N, num_pseudos)  # (N, K)

        # reshape back to (num_groups, group_sizes * num_pseudos) like your original
        X_pseudo = jnp.array(X_sel).reshape(self.num_groups, self.group_sizes * num_pseudos)

      return X_pseudo, X_samples, jnp.array(theta_samples)

    def plot_trace(self):
      """
      Plot trace plots for specified parameters.
      """
      # Convert samples to ArviZ InferenceData object
      idata = az.from_cmdstanpy(posterior=self.fit)
      az.plot_trace(idata, var_names=['theta'], coords={'theta_dim_0': [0, 1, 2]})
      plt.show()

    def generate_summary_table(self):
        """
        Generate and save a summary table for HMC diagnostics as an image.
        """
        # Convert samples to ArviZ InferenceData object
        idata = az.from_cmdstanpy(posterior=self.fit)
        summary = az.summary(idata, var_names=['theta'], coords={'theta_dim_0': [0,1,2]})
        fig, ax = plt.subplots(figsize=(10,2))
        ax.axis('off')
        ax.table(cellText=summary.values, colLabels=summary.columns, rowLabels=summary.index, loc='center')
        plt.tight_layout()
        plt.show()

    def generate_Xi_summary_table(self, xi_indices):
        """
        Summary table for selected X_i variables.
        """
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")
        idata = az.from_cmdstanpy(posterior=self.fit)
        var_names = ['X']
        xi0 = [i-1 for i in xi_indices]
        summary = az.summary(idata, var_names=var_names, coords={'X_dim_0': xi0})
        fig, ax = plt.subplots(figsize=(10,1.4+0.2*len(xi_indices)))
        ax.axis('off')
        ax.table(cellText=summary.values, colLabels=summary.columns, rowLabels=summary.index, loc='center')
        plt.tight_layout()
        plt.show()

    def plot_Xi_trace(self, xi_indices, xi_true_values=None):
        """
        Trace plots for selected X_i variables, with optional true values.
        """
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")
        idata = az.from_cmdstanpy(posterior=self.fit)
        var_names = ['X']
        xi0 = [i-1 for i in xi_indices]
        axes = az.plot_trace(idata, var_names=var_names, coords={'X_dim_0': xi0})
        default_colors = plt.rcParams['axes.prop_cycle'].by_key()['color']
        if xi_true_values is not None:
            for idx, true in enumerate(xi_true_values):
                color = default_colors[idx % len(default_colors)]
                trace_ax = axes[idx,0]
                hist_ax  = axes[idx,1]
                trace_ax.axhline(true, linestyle='--', label=f'True X[{xi_indices[idx]}]')
                hist_ax.axvline(true, linestyle='--', label=f'True X[{xi_indices[idx]}]')
        plt.show()

    def generate_Xi_sd(self, xi_indices):
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")
        idata = az.from_cmdstanpy(posterior=self.fit)
        xi0 = [i-1 for i in xi_indices]
        summary = az.summary(idata, var_names=['X'], coords={'X_dim_0': xi0})
        return summary['sd'].values

    def generate_Xi_r_hat(self, xi_indices):
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")
        idata = az.from_cmdstanpy(posterior=self.fit)
        xi0 = [i-1 for i in xi_indices]
        summary = az.summary(idata, var_names=['X'], coords={'X_dim_0': xi0})
        return summary['r_hat'].values

    def plot_names(self):
        """
        Print available variable names in the InferenceData.
        """
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")
        idata = az.from_cmdstanpy(posterior=self.fit)
        print("Available variables in the dataset:")
        print(idata.posterior.data_vars)

    # ------------------------------------------------------------------
    def extra_hmc_diagnostics(self, show_energy_plot: bool = False):
        if self.fit is None:
            raise ValueError("No fit available. Run sample() first.")

        # Convert to ArviZ InferenceData to access sample_stats
        idata = az.from_cmdstanpy(posterior=self.fit)

        # 1 .  Divergent transitions
        div = idata.sample_stats["diverging"].values
        n_divergent = div.sum()
        total_draws = div.size
        perc_divergent = 100 * n_divergent / total_draws

        # 2 .  Tree‑depth hit counts
        sampler_cfg = self.fit.metadata.cmdstan_config  # dict with sampler args
        configured_max_depth = int(sampler_cfg.get('max_depth', 10))

        treedepth = idata.sample_stats["tree_depth"].values
        n_maxdepth = (treedepth == configured_max_depth).sum()
        perc_maxdepth = 100 * n_maxdepth / total_draws

        # 3 .  Energy‑based Bayesian Fraction of Missing Information (BFMI)
        bfmi_per_chain = az.bfmi(idata)
        bfmi_ok = (bfmi_per_chain > 0.3).all()

        # Print nicely
        print("\n-----------  Additional HMC diagnostics  -----------")
        print(f"Divergent transitions       : {n_divergent}/{total_draws} "
              f"({perc_divergent:.2f}%)")
        print(f"Configured max tree depth    : {configured_max_depth}")
        print(f"Iterations that hit that max : {n_maxdepth}/{total_draws} "
              f"({perc_maxdepth:.2f}%)")
        print(f"Energy‑BFMI per chain       : {bfmi_per_chain}")
        print(f"BFMI > 0.3 for all chains?  : {bfmi_ok}")
        print("-----------------------------------------------------\n")

        # Optional energy plot
        if show_energy_plot:
            az.plot_energy(idata)
            plt.show()

class HMC_alter_sig4:
    """HMC pseudo-sampler for the 4-parameter sigmoid mean function.

    This is an *add-on* class: it does not modify `HMC_alter` and therefore does
    not change any existing behaviour. It is only used when `func.__name__ == "sig4_fun"`.
    """

    def __init__(self, W, Y, func, scale_eps, me_prior, initial_param, group_sizes):
        self.func = func
        self.scale_eps = scale_eps
        self.me_prior = me_prior
        self.initial_param = initial_param
        self.group_sizes = group_sizes

        if self.func.__name__ != "sig4_fun":
            raise ValueError('HMC_alter_sig4 expects func named "sig4_fun".')

        # Flatten grouped inputs
        self.W = np.concatenate(W)
        self.Y = np.concatenate(Y)
        self.N = len(self.W)

        # Stan model specific to sig4
        self.stan_file = "hmc_model_berkson_sig4.stan"

        model_code = """functions {
                    real sig4_fun(vector theta, real x) {
                        return theta[4] + theta[1] * inv_logit(theta[2] * (x - theta[3]));
                    }
                    }

                    data {
                    int<lower=1> N;
                    vector[N] W;
                    vector[N] Y;
                    real<lower=0> me_prior;
                    real<lower=0> scale_eps;
                    vector[4] initial_param;
                    }

                    parameters {
                    vector[N] Z;
                    vector[4] theta;
                    }

                    transformed parameters {
                    vector[N] X;
                    vector[N] mu;
                    X = W + Z * me_prior;
                    for (n in 1:N) {
                        mu[n] = sig4_fun(theta, X[n]);
                    }
                    }

                    model {
                    Z ~ normal(0, 1);
                    theta ~ normal(initial_param, 1);
                    Y ~ normal(mu, scale_eps);
                    }
                    """

        with open(self.stan_file, "w") as f:
            f.write(model_code)

        self.model = CmdStanModel(stan_file=self.stan_file)

    def sample(self, Niter, Nburn, num_pseudos, seed):
        fit = self.model.sample(
            data={
                "N": self.N,
                "W": self.W,
                "Y": self.Y,
                "me_prior": float(self.me_prior),
                "scale_eps": float(self.scale_eps),
                "initial_param": np.asarray(self.initial_param, dtype=float),
            },
            seed=seed,
            chains=1,
            iter_sampling=Niter,
            iter_warmup=Nburn,
            show_progress=False,
        )

        # Extract posterior draws
        X_samples = fit.stan_variable("X")        # (draws, N)
        theta_samples = fit.stan_variable("theta")  # (draws, 4)

        # Match `HMC_alter`'s 2nd return value (`X_reshape`)
        total_M = X_samples.shape[0]
        X_reshape = X_samples.reshape((total_M, -1, self.group_sizes))
        X_reshape = np.transpose(X_reshape, axes=(1, 2, 0)).reshape((-1, self.group_sizes * total_M))

        # Randomly select draws to generate pseudo covariates
        rng = np.random.default_rng(seed)
        selected_indices = rng.choice(X_samples.shape[0], size=num_pseudos, replace=False)
        selected_X = X_samples[selected_indices, :]

        X_pseudo = np.array(selected_X).reshape((num_pseudos, -1, self.group_sizes))
        X_pseudo = np.transpose(X_pseudo, axes=(1, 2, 0)).reshape((-1, self.group_sizes * num_pseudos))

        return X_pseudo, X_reshape, theta_samples

    def plot_trace(self, Niter, Nburn, seed):
        fit = self.model.sample(
            data={
                "N": self.N,
                "W": self.W,
                "Y": self.Y,
                "me_prior": float(self.me_prior),
                "scale_eps": float(self.scale_eps),
                "initial_param": np.asarray(self.initial_param, dtype=float),
            },
            seed=seed,
            chains=4,
            iter_sampling=Niter,
            iter_warmup=Nburn,
            show_progress=False,
        )

        idata = az.from_cmdstanpy(
            fit,
            coords={"theta_dim": [0, 1, 2, 3]},
            dims={"theta": ["theta_dim"]},
        )
        az.plot_trace(idata, var_names=["theta"])
        plt.show()