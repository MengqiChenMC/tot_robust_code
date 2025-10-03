
## Project Overview

- All functions and modules are in the `master` folder, and the required packages are in `requirements.txt`. Use the following command to install them:
  ```sh
  pip3 install -r requirements.txt
  ```
- The scripts for clustering are in the `scripts` folder. There are two scripts: one for the quadratic function and one for the sigmoid function.
  - We need to run different `n` and `theta_star` settings separately.
  - To run the scripts, use the following command format:
  ```sh
  python3 scripts/quad_fun.py
  ```
  - The results will be saved in the `data_from_scripts` folder.
### Testing Section
- I added a testing section to check that all NPL methods run correctly in 1 iteration. Add `-t` or `--test` after the running command to test. For example:
  ```sh
  python3 scripts/sig_fun.py -t
  ```
- I recommend running this first and checking that the results are stored correctly. In particular, it’s worth checking the `MSE_MMD.csv` file to make sure that the MSE values all look reasonable.

## A list of all input arguments
These arguments are all optional.
- Enable testing mode: `-t` or `--test`. It is a store_true argument.
- Experiment name: `-e` or `--experiment_name`. Default = `''`. E.g. `-e different_prior_centering_measures`
- Main comparison goal: `-m` or `--main_comparison_goal`. Default = `'method'`. E.g. `-m prior_coef`
- Splitting parameters: `-s` or `--splitting_params`. Default = `['None', 'None', 'None']`. E.g. `-s ME cr cl`
- Include NLS in the plot: `-n` or `--include_nls`. It is a store_true argument.

Below is an example of a command specifying all input arguments:
```
python3 scripts/sig_fun.py -t -e different_prior_centering_measures -m prior_coef -s ME cr cl -n
```
