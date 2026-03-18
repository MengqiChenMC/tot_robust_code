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
from HMC_class_classical import HMC_classical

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

    def __init__(self, data, B, m, num_pseudos, c, T, seed, lx, ly, prior, scale_x, loc_x, func, scale_eps, initial_param):
        self.B = int(B)
        self.m = m
        self.num_pseudos = num_pseudos
        self.T = int(T)  # truncation limit for DP sample approximation
        self.c = c  # DP concentration parameter
        self.data = data
        self.n = len(self.data[:,0]) # number of observations
        self.seed = seed
        self.scale_x = scale_x
        self.loc_x = loc_x
        self.p = 4 # number of unknown parameters
        self.lx = lx
        self.ly = ly
        if self.lx == -1:
            self.lx = np.sqrt((1/2)*np.median(distance.cdist(self.data[:,0].reshape((self.n,1)),self.data[:,0].reshape((self.n,1)),'sqeuclidean')))
        if self.ly == -1:
            self.ly = np.sqrt((1/2)*np.median(distance.cdist(self.data[:,1].reshape((self.n,1)),self.data[:,1].reshape((self.n,1)),'sqeuclidean')))
        self.prior = prior  
        # Check the unique values of w to get number of groups / values and sizes
        _, idx, self.group_sizes = np.unique(self.data[:,0], return_counts=True, return_index=True)
        self.w_groups = self.data[np.sort(idx),0]
        self.num_groups = len(self.w_groups)
        self.y_empirical = {w: self.data[self.data[:,0] == w, 1] for w in self.w_groups} # empirical Y distribution
        self.func = func
        self.scale_eps = scale_eps
        self.generator = np.random.default_rng(seed=self.seed)
        self.initial_param = initial_param

    def draw_single_sample(self, weights, x_tilde, y_tilde, key):
        """ Draws a single sample from the nonparametric posterior specified via
        the model and the data X"""

        theta_j = self.minimise_MMD(self.data, weights, x_tilde, y_tilde, key)

        return theta_j

    def loss(self, rng, theta, D, xsample):
        """Function to calculate the MMD-based loss for the Gaussian model"""

        #var_eps = (self.scale_eps*2)**2
        var_eps = (self.scale_eps)**2   # reparametrisation to ensure variance of residual error is positive
        N = len(xsample) # be careful with the sizes!
        y = jax.random.multivariate_normal(rng, self.func(theta,xsample), var_eps*jnp.eye(N))
        kyy = k_jax(xsample,y,xsample,y, self.lx, self.ly)
        kxy = k_jax(xsample,y,D[:,0],D[:,1],self.lx, self.ly)
        diag_elements = jnp.diag_indices_from(kyy)
        kyy = kyy.at[diag_elements].set(jnp.repeat(0,N))
        sum1 = jnp.sum(kyy)
        sum2 = jnp.sum(kxy)
        K = (1/(N*(N-1)))*sum1-(2/(N*N))*sum2

        return K

    def draw_samples(self):
        """Draws B samples from the nonparametric posterior"""

        # Sample Dirichlet weights for each bootstrap iteration
        weights = np.zeros((self.B, self.num_groups, self.T+self.group_sizes[0]*self.num_pseudos))
        for i in range(self.num_groups):
          #self.seed += 1
          group_size = self.group_sizes[i]
          dir_params = np.concatenate([(self.c/self.T)*np.ones(self.T), np.ones(group_size*self.num_pseudos)])
          weights_i = dirichlet.rvs(dir_params, size=(self.B,), random_state=self.generator)
          weights[:,i,:] = weights_i
        
        key = jax.random.PRNGKey(self.seed)
        # Sample pseudo-data from prior centering measure
        # Berkson  ### 
        if self.prior == 100:
          x_tilde = multivariate_t.rvs(
                df=2, 
                loc=self.w_groups, 
                size=(self.B, self.T), 
                random_state=self.seed
          )
        else:
          x_tilde = multivariate_normal.rvs(
              mean=(self.prior**2 / (self.prior**2 + self.scale_x**2)) * self.loc_x +
                  (self.scale_x**2 / (self.prior**2 + self.scale_x**2)) * self.w_groups,
              cov=np.eye(self.num_groups) * (1 / (1 / self.scale_x**2 + 1 / self.prior**2)),
              size=(self.B, self.T),
              random_state=self.generator
          )
        #x_tilde = multivariate_t.rvs(df=2, loc=self.w_groups, size=(self.B,self.T), random_state=self.seed)
        #print((self.scale_eps**2) * np.eye(self.num_groups))
                
        # Number of Monte Carlo samples
        num_samples = 50
        # Placeholder for y_tilde samples
        y_tilde_samples = np.zeros((self.B, self.T, self.num_groups))
        for s in range(num_samples):
            # Sample theta from its prior distribution
            sampled_theta = np.random.normal(loc=self.initial_param[:-1], scale=1.0, size=len(self.initial_param[:-1]))
            
            # Generate y_tilde using the sampled theta
            y_tilde = norm.rvs(
                loc=self.func(sampled_theta, x_tilde.flatten()),  # Use sampled theta
                scale=self.scale_eps,
                random_state=self.generator
            )
            
            # Reshape y_tilde and add it to the cumulative sum
            y_tilde_samples += y_tilde.reshape([self.B, self.T, self.num_groups])

        # Take the Monte Carlo average to get the final y_tilde
        y_tilde = y_tilde_samples / num_samples

        # y_tilde = norm.rvs(
        #     loc= self.func(self.initial_param[:-1], x_tilde.flatten()), 
        #     scale= self.scale_eps, 
        #     random_state=self.generator
        #   )
        # y_tilde = y_tilde.reshape([self.B, self.T, self.num_groups])

        # Split random key into B keys
        key, *subkeys = jax.random.split(key, num=self.B+1) 
        # vmap over B bootstrap iterations so each term in the vectorisation is of size (n, T) for weights and (T, n) for x_tilde
        samples = vmap(self.draw_single_sample, in_axes=(0,0,0,0))(weights, x_tilde, y_tilde, jnp.array(subkeys))
        self.sample = np.array(samples)

    def minimise_MMD(self, data, weights, x_tilde, y_tilde, key, Nstep=700, eta=0.01):  #0.1
      """Function to minimise the MMD using adam optimisation from jax"""
      # eta: learning rate
      # Nstep: number of gradient steps

      key, subkey, key1, key2 = jax.random.split(key, num=3 + 1)
      jax.config.update("jax_enable_x64", True)

      # objective function to feed the optimizer
      def obj_fun(theta, Ds, xs, key):
        return self.loss(key,theta,Ds,xs)

      opt_init, opt_update, get_params = optimizers.adam(step_size=eta)

      itercount = itertools.count()

      # Gradient function
      grad_fn = jit(value_and_grad(obj_fun, argnums=0)) # gradient with respect to first argument

      # Function to evaluate gradient and loss value at each step
      def step(step, opt_state, Ds, xs, key):
        value, grad = grad_fn(get_params(opt_state), Ds, xs, key)
        opt_state = opt_update(step, grad, opt_state)
        return value, opt_state

      def take_sample(w, x_tilde, y_tilde, y, key):
        """For one data point (x_i, y_i) draw samples from the corresponding DP"""
        # 
        repeated = jnp.repeat(self.w_groups, self.group_sizes)
        x_psuedo_init = repeated.reshape((self.num_groups,self.group_sizes[0]))
        y_psuedo_init = y.reshape((self.num_groups,self.group_sizes[0]))
        y_pseudo = jnp.repeat(y_psuedo_init, self.num_pseudos, axis=1)
        MH_samples = HMC_classical(x_psuedo_init, y_psuedo_init, self.func, self.scale_eps*2, self.prior, self.scale_x, self.loc_x, self.initial_param[:-1], self.group_sizes[0])
        X_pseudo,_, self.MH_sample = MH_samples.sample(10000, 5000, num_pseudos = self.num_pseudos, seed = self.seed)

        x = jnp.concatenate([jnp.transpose(x_tilde),X_pseudo],axis =1)
        x = jnp.transpose(x)# Size of x is (T+n_j) x n

        y = jnp.concatenate([jnp.transpose(y_tilde),y_pseudo], axis =1)
        y = jnp.transpose(y)

        x_orig = jnp.concatenate([jnp.transpose(x_tilde),x_psuedo_init],axis =1)
        x_orig = jnp.transpose(x_orig)
        
        w_size = jnp.shape(w)[1]

        def sample(w,x,y,key):
            # Pick (x_i, y_i) from size T+1 with corresponding weights
            inds1 = jax.random.choice(key, a=w_size, shape=(self.group_sizes[0],self.m), p=w)  # weights are of size nx(T+1)
            key, subkey = jax.random.split(key) # split the key for second draw
            inds2 = jax.random.choice(subkey, a=w_size, shape=(self.group_sizes[0],self.m), p=w)
            x1 = jnp.take(a=x, indices=inds1.squeeze())
            x2 = jnp.take(a=x, indices=inds2.squeeze())
            y_sample = jnp.take(a=y,indices=inds1.squeeze())
            return x1, x2, y_sample
        
        key, *rng_inputs = jax.random.split(key, self.num_groups+1)
        xs1, xs2, y_sample = vmap(sample, in_axes=(0,1,1,0))(w,x,y,jnp.array(rng_inputs)) # vmap over the second dimension of size n
        #y = y.repeat(self.m)
        D = jnp.zeros((self.m*self.n,2))
        D = D.at[:,0].set(xs1.flatten())
        D = D.at[:,1].set(y_sample.flatten())

        return D, xs2.flatten()

      # Initialization of theta for optimisation: here you can start from a fixed point or uniformly sample from a range of values or from
      # non-linear least squares estimator
      #params = jnp.array([0.,4.,-2.]) # last parameter is variance of error on y and we have reparametrised it
      #param_range = (jnp.array([0., 0., 0., -10.]), jnp.array([4., 4., 4., -2.]))
      #lower, upper = param_range
      #params = jax.random.uniform(subkey, minval=lower, maxval=upper, shape=(self.p,))
      params = self.initial_param
      # initial_guess = [0, 4]
      # params, _ = curve_fit(nonlinear_model, self.data[:,0], self.data[:,1], p0=initial_guess)
      # params = jnp.concatenate([jnp.array(params), jnp.array([-2])])
      opt_state = opt_init(params) # initialise theta at params
      smallest_loss = 1000000
      best_theta = get_params(opt_state)
      DataSet, xsample = take_sample(weights, x_tilde, y_tilde, self.data[:,1], key1)

      key2, *rng_inputs2 = jax.random.split(key2, num=Nstep + 1)
      for i in range(Nstep):
        value, opt_state = step(next(itercount), opt_state, DataSet, xsample, rng_inputs2[i])
        # Update smallest loss and best theta value if loss has decreased - fast version for JAX
        pred =  value < smallest_loss # Prediction is that current value of loss is smaller than smallest_loss
        def true_func(args): # if pred is true update smallest_loss and best_theta
            value, smallest_loss, best_theta, opt_state = args[0], args[1], args[2], args[3]
            smallest_loss = value
            best_theta = get_params(opt_state)
            return smallest_loss, best_theta
        def false_func(args): # if pred is false don't update smallest_loss and best_theta
            value, smallest_loss, best_theta, opt_state = args[0], args[1], args[2], args[3]
            smallest_loss = jnp.array(smallest_loss, dtype='float64')
            return smallest_loss, best_theta
        # Updates smallest loss and best theta if prediction (pred) is correct / if pred is true call true_fanc o/w call false_func
        smallest_loss, best_theta = jax.lax.cond(pred, true_func, false_func, [value, smallest_loss, best_theta, opt_state])

      return  jnp.array([best_theta[0:-1]])