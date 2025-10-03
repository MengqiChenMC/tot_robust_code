
import numpy as np
from jax import numpy as jnp
import os

import matplotlib.pyplot as plt
import seaborn as sns; sns.set()
import math
import pandas as pd
from sklearn.metrics import mean_squared_error
import matplotlib.lines as mlines

def lighten_color(color, amount=0.5):
    """
    From: https://stackoverflow.com/questions/37765197/darken-or-lighten-a-color-in-matplotlib
    Lightens the given color by multiplying (1-luminosity) by the given amount.
    Input can be matplotlib color string, hex string, or RGB tuple.

    Examples:
    >> lighten_color('g', 0.3)
    >> lighten_color('#F034A3', 0.6)
    >> lighten_color((.3,.55,.1), 0.5)
    """
    import matplotlib.colors as mc
    import colorsys
    try:
        c = mc.cnames[color]
    except:
        c = color
    c = colorsys.rgb_to_hls(*mc.to_rgb(c))
    return colorsys.hls_to_rgb(c[0], 1 - amount * (1 - c[1]), c[2])

def plot_regression_comparison(posterior_samples, x_sets, data_sets, func, theta_star, combinations, filtered_names, non_numeric_params, dimensions = None):
    if dimensions is None:
      num_cols = len(filtered_names)
      num_rows = len(combinations)//num_cols
      if num_cols*num_rows < len(combinations):
        num_cols = num_cols + 1
    else:
      num_rows = dimensions[0]
      num_cols = dimensions[1]

    fig, ax_array = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 4 * num_rows), squeeze=False)
    all_ys = []

    for index, combination in enumerate(combinations):
        posteriors = posterior_samples[:, :, index]
        thetas = jnp.mean(posteriors, axis=0).flatten()
        xis_star = x_sets[:, index]
        data = data_sets[:, :, index]

        Y = func(thetas, xis_star)
        Y_real = func(theta_star, xis_star)

        # Collect all y-values to determine common ylim
        all_ys.extend(data[:, 1].tolist())
        all_ys.extend(Y.tolist())
        all_ys.extend(Y_real.tolist())

    # Determine common ylim
    ylim_min, ylim_max = min(all_ys), max(all_ys)

    # Plotting with adjusted ylim and without individual legends
    for ax, (index, combination) in zip(ax_array.flatten(), enumerate(combinations)):
        if index >= len(combinations):  # If there are more subplots than combinations
            ax.axis('off')  # Hide extra subplots
            continue

        posteriors = posterior_samples[:, :, index]
        thetas = jnp.mean(posteriors, axis=0).flatten()
        xis_star = x_sets[:, index]
        data = data_sets[:, :, index]

        xis_star_sorted = np.sort(xis_star)
        Y = func(thetas, xis_star_sorted)
        Y_real = func(theta_star, xis_star_sorted)
        ax.scatter(data[:, 0], data[:, 1], marker="x", label='Observed data', color='cadetblue', alpha=0.4)
        ax.scatter(xis_star, data[:, 1], marker="o", label='Real data', color='indianred', alpha=0.4)
        ax.plot(xis_star_sorted, Y_real, label='True', color='dimgrey', lw=2)
        ax.plot(xis_star_sorted, Y, label='R-MEM (MMD)', color='goldenrod', lw=2)

        param_values = {name: value for name, value in zip(filtered_names, combination)}
        print(param_values)
        title = ', '.join([
        f'{name}={value}' if name in non_numeric_params else f'{name}={value:.1f}'
        for name, value in param_values.items()
        ])
        ax.set_title(title, fontsize=14)
        ax.set_ylim(ylim_min, ylim_max)  # Set common y-axis limits

        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
        ax.grid(True)

    # Add a single shared legend
    handles, labels = ax_array[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.5, -0.01), fancybox=True, shadow=True, ncol=4)

    plt.tight_layout()
    plt.show()

def plot_posteriors(posterior_samples, theta_star, B, combinations, filtered_names, non_numeric_params):
    p = len(theta_star)
    B = B[0]

    theta_data = np.transpose(posterior_samples, (1, 2, 0))
    theta_data = np.reshape(theta_data, (len(combinations) * p, B))
    df_all = pd.DataFrame({'theta_{}'.format(k): theta_data[k, :] for k in range(len(combinations) * p)})

    unique_me_values, me_indices = np.unique([comb[filtered_names.index('ME')].item() for comb in combinations], return_index=True)
    unique_me_values = unique_me_values[np.argsort(me_indices)]

    for me_value in unique_me_values:
        me_combinations = [comb for comb in combinations if comb[filtered_names.index('ME')] == me_value]
        n_combinations = len(me_combinations)
        
        fig, ax_array = plt.subplots(p, n_combinations, figsize=(3 * n_combinations, 3 * p), sharey='row')
        
        for i, ax in enumerate(ax_array.flatten()):
            combination_index = i % n_combinations
            theta_index = i // n_combinations
            combination = me_combinations[combination_index]
            
            indices = [idx for idx, comb in enumerate(combinations) if comb[filtered_names.index('ME')] == me_value]
            data_idx = combination_index * p + theta_index
            color = sns.color_palette('colorblind', n_combinations)[combination_index % n_combinations]
            
            title = ' , '.join(f'{filtered_names[idx]}={val}' if filtered_names[idx] in non_numeric_params else f'{filtered_names[idx]}={val:.1f}'
                               for idx, val in enumerate(combination[:-1]))
            sns.kdeplot(data=df_all, x=f"theta_{indices[combination_index] * p + theta_index}", linestyle="-", linewidth=2, ax=ax, alpha=0.3, color=color, fill=True, common_norm=False, legend=False)
            ax.set_xlabel(r'$\theta_{}$'.format(theta_index + 1), fontsize=12)
            ax.set_title(title, fontsize=12)
            ax.axvline(theta_star[theta_index], color='black', linestyle='--', linewidth=1)
            posterior_mean = df_all[f"theta_{indices[combination_index] * p + theta_index}"].mean()
            ax.axvline(posterior_mean, color='darkgreen', linestyle='-', linewidth=1)
            if combination_index == 0:
                ax.set_ylabel('Density', fontsize=12)
        
        fig.subplots_adjust(right=0.8)
        true_theta_handle = mlines.Line2D([], [], color='black', linestyle='--', linewidth=1, label='True θ')
        posterior_mean_handle = mlines.Line2D([], [], color='darkgreen', linestyle='-', linewidth=1, label='Posterior Mean')
        fig.legend(handles=[true_theta_handle, posterior_mean_handle], loc='center left', bbox_to_anchor=(1.01, 0.5))
        
        plt.tight_layout()
        plt.show()

def plot_mse_boxplots(dir_path, ME_type, experiment_name, main_comparison_goal = 'method', splitting_params = ['None', 'None', 'None'], include_nls = False, from_script = False):
  
    FS = {"base": 32, "title": 32, "suptitle": 32, "axis_label": 32, "ticks": 32, "legend": 32}
    plt.rcParams.update({
        "font.size": FS["base"],
        "axes.titlesize": FS["title"],
        "axes.labelsize": FS["axis_label"],
        "xtick.labelsize": FS["ticks"],
        "ytick.labelsize": FS["ticks"],
        "legend.fontsize": FS["legend"],
        "pdf.fonttype": 42, "ps.fonttype": 42
    })
    sns.set_style("whitegrid")
    
    df_path = os.path.join(dir_path,'MSE_MMD.csv')
    df = pd.read_csv(df_path)

    if ME_type == 'berkson':
        rename_map = {
            "npl_HMC_imp": "NPL-HMC",
            "npl_separate": "R-MEM",
        }
    else:
        rename_map = {
            "npl_HMC_classical_imp": "NPL-HMC",
            "npl_separate_classical": "R-MEM",
        }
    if 'method' in df.columns:
        df['method'] = df['method'].replace(rename_map)

    if include_nls:
        nls_data = df[df['method'] == df['method'][0]].copy()
        nls_data['method'] = 'NLS'
        nls_data['mse'] = nls_data['cf_mse']
        df = pd.concat([df, nls_data], ignore_index=True).copy()

    nls_data = df[df['method'].str.contains('HMC')].copy()
    nls_data['method'] = 'HMC'
    nls_data['mse'] = nls_data['MH_mse']
    df = pd.concat([df, nls_data], ignore_index=True).copy()

    mse_index = df.columns.get_loc('mse')
    parameters_list = {col: df[col].unique().tolist() for col in df.columns[:mse_index] if col != 'seed' and col != main_comparison_goal}
    fixed_parameters = {name: val[0] for name, val in parameters_list.items() if len(val) == 1}
    varied_parameters = {name: val for name, val in parameters_list.items() if len(val) > 1}

    fixed_configuration = ', '.join([
        f'{name}={value}' if isinstance(value, str) else f'{name}={value:.1f}'
        for name, value in fixed_parameters.items() if name not in splitting_params
    ])

    def format_parameters(row, varied_params):
        param_settings = []
        for param in varied_params:
            if param not in splitting_params:
                if isinstance(row[param], float):
                    param_settings.append(f"{param}={row[param]:.1f}")
                else:
                    param_settings.append(f"{param}={row[param]}")
        return ', '.join(param_settings)

    df['Parameter Setting'] = df.apply(lambda row: format_parameters(row, varied_parameters.keys()), axis=1)

    df['RMSE'] = df['mse'] ** 0.5

    def calculate_y_lims(data):
        q1 = data['RMSE'].quantile(0.25)
        q3 = data['RMSE'].quantile(0.85)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        return (max(lower_bound, 0), upper_bound)

    sub1, sub2, sub3 = splitting_params
    splitting_param_values = {}
    for param in splitting_params:
        if param in parameters_list:
            splitting_param_values[param] = varied_parameters[param] if param in varied_parameters else [fixed_parameters[param]]
        else:
            splitting_param_values[param] = [0]

    sub1_values = splitting_param_values[sub1]
    sub2_values = splitting_param_values[sub2]
    sub3_values = splitting_param_values[sub3]

    for sub1_value in sub1_values:
        plt.figure(figsize=(16, 12))
        plot_count = 1
        sub1_df = df[df[sub1] == sub1_value].copy() if sub1 in parameters_list else df
        y_bounds = calculate_y_lims(sub1_df)
        for sub2_value in sub2_values:
            sub2_df = sub1_df[sub1_df[sub2] == sub2_value].copy() if sub2 in parameters_list else sub1_df
            for sub3_value in sub3_values:
                sub3_df = sub2_df[sub2_df[sub3] == sub3_value].copy() if sub3 in parameters_list else sub2_df
                plt.subplot(len(sub2_values), len(sub3_values), plot_count)
                y_lims = y_bounds
                unique_hue_values = df[main_comparison_goal].nunique()
                palette = sns.color_palette("colorblind", unique_hue_values)
                ax = sns.boxplot(x='Parameter Setting', y='RMSE', hue=main_comparison_goal, data=sub3_df, showfliers=True, palette=palette)
                plt.xlabel('')
                plt.ylabel('RMSE')
                plt.xticks(rotation=0, ha='center')
                title_parts = []
                if sub2 in parameters_list:
                    title_parts.append(f'{sub2}={sub2_value}')
                if sub3 in parameters_list:
                    title_parts.append(f'{sub3}={sub3_value}')
                plt.title(', '.join(title_parts))
                plt.ylim(y_lims)
                if plot_count == 1:
                    ax.legend(title=main_comparison_goal)
                else:
                    leg = ax.get_legend()
                    if leg is not None:
                        leg.remove()
                plot_count += 1

        plt.tight_layout()
        master_title = f'{ME_type}: RMSE comparison '
        #other_parameters = 'fixed parameters: ' + fixed_configuration if len(fixed_configuration)>0 else ''
        #plot_title = master_title + f'{sub1} = {sub1_value} ' + other_parameters if sub1 in parameters_list else master_title + other_parameters
        plot_title = master_title
        plt.suptitle(plot_title, y=1.02)
        if sub1 in parameters_list:
            plot_path = os.path.join(dir_path, f'{experiment_name}_RMSE_comparison_{sub1}_{sub1_value}.png')
        else:
            plot_path = os.path.join(dir_path, f'{experiment_name}_RMSE_comparison.png')
        
        plt.savefig(plot_path, bbox_inches='tight', dpi=300)

    print('boxplots created and saved')
