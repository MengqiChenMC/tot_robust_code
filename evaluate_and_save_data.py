import numpy as np
from jax import numpy as jnp
import os

import matplotlib.pyplot as plt
import seaborn as sns; sns.set()
import math
import pandas as pd
from sklearn.metrics import mean_squared_error
import matplotlib.lines as mlines

def evaluate_errors(posterior_samples, theta_star, combinations, key_parameter_names):
    p = len(theta_star)
    n_combinations = len(combinations)

    theta_data = np.transpose(posterior_samples, (1, 2, 0))
    theta_data = np.reshape(theta_data, (n_combinations * p, -1))
    df_all = pd.DataFrame({'theta_{}'.format(k): theta_data[k, :] for k in range(n_combinations * p)})
    
    mse_combinations = []

    for i in range(n_combinations * p):
        combination_index = i % n_combinations
        theta_index = i // n_combinations

        posterior_mean = df_all[f"theta_{i}"].mean()
        squared_error = (theta_star[theta_index] - posterior_mean) ** 2

        if theta_index == 0:  # Initialize dictionary for new combination
            mse_combinations.append({'mse': squared_error, 'theta0_sq_error': squared_error if theta_index == 0 else 0,
                                     'theta1_sq_error': squared_error if theta_index == 1 else 0,
                                     'theta2_sq_error': squared_error if theta_index == 2 else 0})
        else:
            mse_combinations[combination_index]['mse'] += squared_error
            mse_combinations[combination_index][f'theta{theta_index}_sq_error'] = squared_error

    mse_df = pd.DataFrame(mse_combinations)
    for idx, filtered_name in enumerate(key_parameter_names):  # Exclude the last parameter for now
        mse_df[filtered_name] = [comb[idx] for comb in combinations]
    mse_df = mse_df[key_parameter_names + ['mse', 'theta0_sq_error', 'theta1_sq_error', 'theta2_sq_error']]  # Reorder columns to show MSE and individual errors

    return mse_df

def save_data(dir_path,x_sets,data_sets,posterior_samples,theta_star, combinations, key_parameter_names,ls_mse, MH_mse_list):
    
    df_x_sets = pd.DataFrame(x_sets)
    x_sets_path = os.path.join(dir_path, 'x_sets.csv')
    df_x_sets.to_csv(x_sets_path, index=False,header=False)

    n, m, p = data_sets.shape
    transposed_data = data_sets.transpose(0, 2, 1)
    data_sets_2d = pd.DataFrame(transposed_data.reshape(n, m * p))
    data_sets_path = os.path.join(dir_path, f"data_sets.csv")
    data_sets_2d.to_csv(data_sets_path, index=False,header=False)

    mse_df = evaluate_errors(posterior_samples, theta_star, combinations, key_parameter_names)
    mse_df['cf_mse'] = ls_mse
    mse_df['MH_mse'] = MH_mse_list
    df_path = os.path.join(dir_path, 'MSE_MMD.csv')
    mse_df.to_csv(df_path, index=False)

    p = len(theta_star)
    n_combinations = len(combinations)
    theta_data = np.transpose(posterior_samples, (1, 2, 0))
    theta_data = np.reshape(theta_data, (n_combinations * p, -1))
    df_all = pd.DataFrame({'theta_{}'.format(k): theta_data[k, :] for k in range(n_combinations * p)})

    cols_theta_0 = [col for col in df_all if int(col.split('_')[1]) // n_combinations == 0]
    df_theta_0 = df_all[cols_theta_0]
    df_theta_0_path = os.path.join(dir_path, 'theta_0.csv')
    df_theta_0.to_csv(df_theta_0_path, index=False)

    # Columns for theta_1
    cols_theta_1 = [col for col in df_all if int(col.split('_')[1]) // n_combinations == 1]
    df_theta_1 = df_all[cols_theta_1]
    df_theta_1_path = os.path.join(dir_path, 'theta_1.csv')
    df_theta_1.to_csv(df_theta_1_path, index=False)

    # Columns for theta_2
    cols_theta_2 = [col for col in df_all if int(col.split('_')[1]) // n_combinations == 2]
    df_theta_2 = df_all[cols_theta_2]
    df_theta_2_path = os.path.join(dir_path, 'theta_2.csv')
    df_theta_2.to_csv(df_theta_2_path, index=False)

    print(f'\n data saved in {dir_path}')
