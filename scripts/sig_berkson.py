import os
import sys
import argparse

script_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(script_dir, os.pardir))
sys.path.insert(0, parent_dir)

import numpy as np
from jax import numpy as jnp
from itertools import product

import pandas as pd
from sample_and_train import *
from plotting_functions import *
from tqdm import tqdm
from evaluate_and_save_data import *

def quad_fun(theta,x):
    return theta[0] + theta[1]*x + theta[2]*x**2

def sig_fun(theta, x):
    return jnp.divide(theta[0],(1+jnp.exp(-theta[1]*(x-theta[2]))))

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


if testing:
    '''use this to test if it runs properly'''
    ME_type = ['berkson']
    contaminated_ratio = jnp.array([0.1])
    contaminated_level = jnp.array([9])
    method = ['npl_HMC_imp','npl_separate'] #testing that all npl scripts run
    seed = np.arange(13,14,1)
    n = jnp.array([20])
    m = jnp.array([1])
    prior_coef = jnp.array([0.7]) # 100 gives the t distribution
    scale_nu = jnp.array([2]) # Specify different values of stadnard deviation of ME (try as many as you want)
    c = jnp.array([0.001]) # You can also try different values of c parameter in DP
    w_x_dist = ['normal']
    num_pseudo = jnp.array([2])
else:
    # initialise changinig variables
    ME_type = ['berkson']
    contaminated_ratio = jnp.array([0.1])
    contaminated_level = jnp.array([9])
    method = ['npl_HMC_imp','npl_separate'] # npl_HMC_imp, npl_joint, npl_HMC, npl_MH, npl_MH_imp
    seed = np.arange(10,110,1)
    n = jnp.array([100])
    m = jnp.array([1])
    prior_coef = jnp.array([0.7]) # 100 gives the t distribution
    scale_nu = jnp.array([1.0,1.5,2.0,2.5,3.0]) # Specify different values of stadnard deviation of ME (try as many as you want)
    c = jnp.array([0.0001]) # You can also try different values of c parameter in DP
    w_x_dist = ['normal']
    num_pseudo = jnp.array([3])


# initialise fixed variables
func = sig_fun
theta_map = {
    quad_fun: jnp.array([3, 1, 2]),
    sig_fun: jnp.array([5, 1, 0.02])
}

theta_len = 3
repetition = jnp.array([3])
loc_x = jnp.array([0])
scale_x = jnp.array([2])
scale_eps = jnp.array([0.5])  # True value of \sigma^2_{\epsilon}
B = jnp.array([200])
T = jnp.array([100]) #
parameters = {
    "ME_type": ME_type,
    "seed": seed,
    "method": method,
    "num_groups": n,
    "group size": repetition,
    "loc_x": loc_x,
    "scale_x": scale_x,
    "prior_coef":prior_coef,
    "ME": scale_nu,
    "scale_eps": scale_eps,
    "B": B,
    "m": m,
    "num_pseudo": num_pseudo,
    "c": c,
    "T": T,
    "cr": contaminated_ratio,
    "cl": contaminated_level,
    "w_x_dist": w_x_dist
}

non_numeric_params = ["ME_type","method","w_x_dist"]
key_parameter_names = list(['seed','method','prior_coef','ME','m',"num_pseudo",'c','cr','cl',"w_x_dist"])
key_parameters = {name: val for name, val in parameters.items() if name in key_parameter_names}
combinations = list(product(*key_parameters.values()))

theta_star = theta_map[func]
filtered_parameters = {name: val for name, val in parameters.items() if len(val) >= 2}
filtered_names = list(filtered_parameters.keys())
filtered_combinations = list(product(*filtered_parameters.values()))
num_config = len(combinations)
posterior_samples = np.zeros((int(B[0]), theta_len, num_config))
data_sets = np.zeros((int(n[0])*int(repetition[0]), 2, num_config))
x_sets = np.zeros((int(n[0])*int(repetition[0]), num_config))
ls_mse = np.zeros(num_config)
MH_mse_list = np.zeros(num_config)
parameter_product_list = list(product(*parameters.values()))

with open(progress_file, 'w') as f:
    for p, params in tqdm(enumerate(parameter_product_list), total=len(parameter_product_list), desc='Progress', leave=True, file=f):
        param_values = {name: value for name, value in zip(key_parameter_names, combinations[p])}

        configuration = ', '.join([
            f'{name}={value}' if name in non_numeric_params else f'{name}={value:.1f}'
            for name, value in param_values.items()
        ])
        message = "SIG: training for parameters " + configuration
        tqdm.write(message, file=f)

        # Execution of the loop here will naturally delay the clearing, making sleep unnecessary
        theta_star = theta_map[func]
        params = list(params)
        params.append(theta_star)
        params.append(func)
        sample, data, x, mse, MH_mse= train_(params)
        posterior_samples[:, :, p] = sample.reshape((int(B[0]), len(theta_star)))
        data_sets[:, :, p] = data
        x_sets[:, p] = x
        ls_mse[p] = mse
        MH_mse_list[p] = MH_mse

        tqdm.write("\033[F\033[K", end='\r', file=f)

# data_full = pd.read_csv('/dcs/pg23/u5560591/tot_robust/data_from_scripts/berkson/ex_cluster_sig_n100_theta[5.0,1.0,0.02]_ME_list_100_3/data_sets.csv',header=None).to_numpy()
# x_full = pd.read_csv('/dcs/pg23/u5560591/tot_robust/data_from_scripts/berkson/ex_cluster_sig_n100_theta[5.0,1.0,0.02]_ME_list_100_3/x_sets.csv',header=None).to_numpy()
# with open(progress_file, 'w') as f:
#     for p, params in tqdm(enumerate(parameter_product_list), total=len(parameter_product_list), desc='Progress', leave=True, file=f):
#         param_values = {name: value for name, value in zip(key_parameter_names, combinations[p])}

#         configuration = ', '.join([
#             f'{name}={value}' if name in non_numeric_params else f'{name}={value:.1f}'
#             for name, value in param_values.items()
#         ])
#         message = "SIG: training for parameters " + configuration
#         tqdm.write(message, file=f)

#         # Execution of the loop here will naturally delay the clearing, making sleep unnecessary
#         theta_star = theta_map[func]
#         params = list(params)
#         params.append(theta_star)
#         params.append(func)
#         data = data_full[:, 2*p:2*p+2]
#         x = x_full[:, p]
#         params.append(data)
#         params.append(x)
#         sample, data, x, mse, MH_mse = train_with_data(params)
#         posterior_samples[:, :, p] = sample.reshape((int(B[0]), len(theta_star)))
#         data_sets[:, :, p] = data
#         x_sets[:, p] = x
#         ls_mse[p] = mse
#         MH_mse_list[p] = MH_mse

#         tqdm.write("\033[F\033[K", end='\r', file=f)

theta_star_str = ','.join([str(x) for x in theta_star])
prefix = 'test' if testing else 'ex'
experiment_name = f'{prefix}_cluster_sig_n{int(n[0])}_theta[{theta_star_str}]_{args.experiment_name}'
dir_path = os.path.join('data_from_scripts/berkson', experiment_name)
# Create the directory if it does not exist
if not os.path.exists(dir_path):
    os.makedirs(dir_path)

save_data(dir_path,x_sets,data_sets,posterior_samples,theta_star, combinations, key_parameter_names,ls_mse, MH_mse_list)

print(f'\nJob completed: results saved in {dir_path}')

plot_mse_boxplots(dir_path, ME_type[0],experiment_name, args.main_comparison_goal, args.splitting_params, args.include_nls, from_script = True)