# tuning the hyperparameters
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def tune(grid, run, *, T_TUNE, R_TUNE, SEED_TUNE, **sim):
    # store the results from every experiment
    rows = []

    for name, (cls, param, values) in grid.items():

        print(f"Tuning {name}...")

        for value in values:

            results = run(name, cls, T=T_TUNE, R=R_TUNE, seed=SEED_TUNE, **sim, **{param: value})

            # get cumulative regret at the final checkpoint
            final_regret = results["regret"][:, -1]

            # calc the avg regret and standard error
            mean_regret = final_regret.mean()

            regret_se = (final_regret.std(ddof=1) / np.sqrt(R_TUNE)) # to use for error bars on plots later

            rows.append({"method": name,
                        "param": param,
                        "value": value,
                        "regret": mean_regret,
                        "regret_se": regret_se,
                        "P(identify)": results["p_identify"][-1],
                        "seconds": results["seconds"]})
            
        print(f"{name}: done")

    # convert he experiment results to a dataframe
    tuning = pd.DataFrame(rows)

    # pick each method's setting with the lowest regret
    best_params = {}
    for name, group in tuning.groupby("method", sort=False):

        # find the row with the lowest avg regret
        best_index = group["regret"].idxmin()
        best_row = tuning.loc[best_index]

        # extract the best param and its value
        param = best_row["param"]
        value = float(best_row["value"])

        # store the selected hyperparameter
        best_params[name] = {param: value}

    return tuning, best_params

# plot the results
def plot_tuning(tuning, best_params, T_TUNE):
    
    # 2x4 grid of plots
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5))

    # plot each alg's tuning results
    for ax, (name, g) in zip(axes.flat, tuning.groupby("method", sort=False)):

        # plot the regret against the tested param values
        ax.errorbar(g["value"],
                    g["regret"],
                    yerr=1.96 * g["regret_se"],
                    marker="o",
                    capsize=3)
        
        chosen_value = list(best_params[name].values())[0]

        # highlight the selected value
        ax.scatter([chosen_value],
                [g["regret"].min()],
                s=120, facecolors="none",
                edgecolors="tab:orange",
                lw=2,
                zorder=3)
        
        # make the plot labels
        parameter = g["param"].iloc[0]

        ax.set_xscale("log")
        ax.set_title(name)
        ax.set_xlabel(parameter)
        ax.set_ylabel(f"Regret after {T_TUNE:,} rounds")

    # hide the unused eigth panel
    axes.flat[-1].axis("off")

    # title
    fig.suptitle("Hyperparameter tuning (orange circle = chosen; bars = 95% interval)", x=0.02, ha="left")
    plt.tight_layout()
    plt.show()
