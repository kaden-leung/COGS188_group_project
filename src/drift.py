"""Drift experiments: the same methods as in the main comparison, run while click rates change over time."""
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re
from IPython.display import display

# Methods that forget. Each one is its normal method plus one extra step:
# every trial discount the memory by gamma
def discounted_methods(grids):

    # retrieve the original alg classes
    EpsilonGreedy = grids["ε-greedy"][0]
    Optimistic = grids["Optimistic init"][0]
    UCB = grids["UCB"][0]
    Thompson = grids["Thompson sampling"][0]

    class DiscountedEpsGreedy(EpsilonGreedy):

        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)

            self.gamma = gamma

            # track the actual impressions separate from the discounted impressions
            self.exposure = np.zeros((R, K))

        def update(self, items, clicks, u):

            # reduce the influence of prev observations by multiplying by discount param: gamma
            self.shown *= self.gamma
            self.clicked *= self.gamma

            # add the latest obs
            super().update(items, clicks, u)

            # track the actual item exposure without discounting
            self.exposure[self.rows, items] += 1

    class DiscountedOptimistic(Optimistic):

        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)

            self.gamma = gamma
            self.exposure = np.zeros((R, K))

        def update(self, items, clicks, u):
            self.shown *= self.gamma
            self.clicked *= self.gamma

            super().update(items, clicks, u)

            self.exposure[self.rows, items] += 1

    class DiscountedUCB(UCB):

        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)

            self.gamma = gamma
            self.exposure = np.zeros((R, K))

        def score(self, t):

            # calc the total discounted impressions
            total = self.shown.sum(1, keepdims=True)

            # calc the exploration bonus
            bonus = self.c * np.sqrt(np.log(total + 2) / np.maximum(self.shown, 1e-9))

            # combine est click rates and exploration bonuses and prioritize forgotten items
            return np.where(self.shown < 1e-6, 1e9, self.rate() + bonus)
        
        def update(self, items, clicks, u):

            self.shown *= self.gamma
            self.clicked *= self.gamma

            super().update(items, clicks, u)

            self.exposure[self.rows, items] += 1

    class DiscountedThompson(Thompson):

        def __init__(self, R, K, T, gamma, **settings):
            super().__init__(R, K, T, **settings)

            self.gamma = gamma
            self.exposure = np.zeros((R, K))

        def update(self, items, clicks, u):

            self.shown *= self.gamma
            self.clicked *= self.gamma

            super().update(items, clicks, u)

            self.exposure[self.rows, items] += 1

    return {"ε-greedy": DiscountedEpsGreedy,
            "Optimistic init": DiscountedOptimistic,
            "UCB": DiscountedUCB,
            "Thompson sampling": DiscountedThompson}

# one experiment with changing click rates:
# this sim is divided into equal-length blocks. during the block shoppers click according to mu, and regret is measured against the env's best slate

def run_drift(name, cls, blocks, T_run, *, R, K, n, CHECK, rng, **settings):

    # initialize the alg and experiment
    n_blocks = len(blocks)
    method = cls(R, K, T_run, **settings)

    # generate shoppers for every repetition and trial
    shopper = rng.integers(0, n, size=(R, T_run))

    # track performance
    regret = np.zeros((R, T_run))
    clicks_expected = np.zeros((R, T_run))

    # the method's favourite item at each checkpoint
    guess = np.zeros((R, T_run // CHECK), dtype=int)

    start = time.perf_counter()

    # run the experiment
    for t in range(T_run):

        mu, best_value = blocks[t * n_blocks // T_run]
        u = shopper[:, t]

        # the 3 items shown, one row per repetition
        items = method.choose(t, u)

        # true click probability of each shown item right now
        p = mu[u[:, None], items, np.arange(3)]

        # the simulator draws the clicks
        clicks = (rng.random((R, 3)) < p).astype(float)
        method.update(items, clicks, u)

        clicks_expected[:, t] = p.sum(1)

        # clicks lost compared with the best slate right now
        regret[:, t] = best_value[u] - clicks_expected[:, t]
        if (t + 1) % CHECK == 0:
            guess[:, t // CHECK] = method.best_guess()

    # retrieve the total item exposure
    shown = getattr(method, "exposure", method.shown)
    share = np.sort(shown / shown.sum(1, keepdims=True), axis=1)[:, ::-1]

    # cumulative regret at each checkpoint
    return {"regret_curve": regret.cumsum(1)[:, CHECK - 1::CHECK],
            
            # total regret, one value per repetition
            "regret": regret.sum(1),

            # total expected clicks, one value per repetition
            "clicks": clicks_expected.sum(1),
            "guess": guess,
            "top3_share": share[:, :3].sum(1).mean(),
            "seconds": time.perf_counter() - start}


# ---------------------------------------------------------------------------
# Which methods to run
# ---------------------------------------------------------------------------
def make_method_list(grids, best_params, T_run, K, divisors):
    """A list of dicts: label, class, settings, method (for colours), keeps_all_data, line style."""

    classes = {name: grids[name][0] for name in grids}

    # retrieve the best tuned A/B testing exploration fraction
    test_share = best_params["A/B test"]["explore_frac"]

    runs = [
        # A/B test with equal exploration throughout
        {"label": "A/B test (even split, whole run)",
         "cls": classes["A/B test"],
         "settings": {"explore_frac": 1.0},
         "method": "A/B test (even split)",
         "keeps_all_data": True,
         "style": "-"},

        # A/B test that explores first
        {"label": f"A/B test ({test_share:.0%} test, then commit)", "cls": classes["A/B test"],
         "settings": best_params["A/B test"],
         "method": "A/B test",
         "keeps_all_data": True,
         "style": "-"},
    ]

    # add the original bandits
    for name in ["ε-greedy", "Optimistic init", "Gradient bandit", "UCB", "Thompson sampling", "LinUCB"]:
        runs.append({"label": name, "cls": classes[name], "settings": best_params[name],
                    "method": name, "keeps_all_data": True, "style": "-"})

    # create the discounted alg classes
    discounted = discounted_methods(grids)

    # shorter names for plot labels
    short_name = {"ε-greedy": "ε-greedy", "Optimistic init": "optimistic init", "UCB": "UCB", "Thompson sampling": "TS"}

    # test two diff memory lengths (T/2, T/8)
    for divisor, style in zip(divisors, ["-", "--"]):

        memory = T_run // divisor
        gamma = 1 - 1 / memory

        for name, cls in discounted.items():

            # complete the original tuned settings with gamma
            settings = {**best_params[name], "gamma": gamma}

            # prevent the Thompson prior from overwhelming the discounted data
            if name == "Thompson sampling":
                max_prior = int(0.5 * memory * 3 / K)
                settings["b0"] = min(best_params[name]["b0"], max_prior)

            runs.append({"label": f"Discounted {short_name[name]} (memory T/{divisor})",
                        "cls": cls,
                        "settings": settings,
                        "method": name,
                        "keeps_all_data": False, "style": style})
    return runs


# Summary table and figure
def summary_table(runs, results, a_avg, a_now, R):

    # use the even-split A/B as a baseline
    even_split_clicks = results["A/B test (even split, whole run)"]["clicks"].mean()
    rows = {}

    for run in runs:

        r = results[run["label"]]

        rows[run["label"]] = {

            # calculate the performance metrics
            "clicks vs even split (%)": 100 * (r["clicks"].mean() / even_split_clicks - 1),
            "final cumulative regret": r["regret"].mean(),
            "std error of regret": r["regret"].std(ddof=1) / np.sqrt(R),

            # final favourite = best item on average
            "P(name a*_avg)": (r["guess"][:, -1] == a_avg).mean(),

            # final favourite = best item at the end
            "P(name a*_now)": (r["guess"][:, -1] == a_now).mean(),
            "top-3 exposure share": r["top3_share"],
            "compute time (s)": r["seconds"]}
        
    return pd.DataFrame(rows).T


def plot_scenario(title, runs, results, leader, T_run, CHECK):

    n_blocks = len(leader)

    # determine the trials corresponding to each checkpoint
    checkpoints = np.arange(CHECK, T_run + 1, CHECK)

    # find the best item at each checkpoint
    leader_now = leader[(checkpoints - 1) * n_blocks // T_run]

    # assign consistent colors to the alg names
    names = ["A/B test (even split)", "A/B test", "ε-greedy", "Optimistic init", "Gradient bandit", "UCB", "Thompson sampling", "LinUCB"]
    color = {name: plt.cm.tab10(i) for i, name in enumerate(names)}

    fig, ax = plt.subplots(2, 2, figsize=(14, 9), sharex=True, sharey="row")

    for run in runs:

        r = results[run["label"]]

        # separate algs that retain all data from the discounted ones
        col = 0 if run["keeps_all_data"] else 1

        # plot regret
        ax[0, col].plot(checkpoints,
                        r["regret_curve"].mean(0),
                        color=color[run["method"]],
                        ls=run["style"],
                        label=run["label"])
        
        ax[1, col].plot(checkpoints,
                        (r["guess"] == leader_now).mean(0),
                        color=color[run["method"]], ls=run["style"],
                        label=run["label"])

    for a in ax.ravel():
        # dotted lines mark where the click rates change
        for edge in np.arange(1, n_blocks) * T_run / n_blocks:
            a.axvline(edge, color="gray", lw=0.8, ls=":")
    ax[0, 0].set_title("Methods that keep all their data")
    ax[0, 1].set_title("Methods that discount old data (solid: T/2, dashed: T/8)")
    ax[0, 0].set_ylabel("Cumulative regret (vs the best slate at each time)")
    ax[1, 0].set_ylabel("P(guess = current best item)")
    ax[1, 0].set_xlabel("Trial"); ax[1, 1].set_xlabel("Trial")
    ax[0, 0].legend(fontsize=7); ax[0, 1].legend(fontsize=7)
    fig.suptitle(title, x=0.01, ha="left")
    plt.tight_layout(); plt.show()


# One scenario from start to finish
def run_scenario(title, mu_blocks, *, grids, best_params, best_slate, R, K, n, CHECK, rng, T_run=200_000, divisors=(2, 8)):
    """mu_blocks: list of click-rate arrays, one per block of the experiment (days, or phases)."""

    blocks = [(mu, best_slate(mu)[0]) for mu in mu_blocks]

    # click rate of each item in each block
    item_rates = np.array([mu.mean(axis=(0, 2)) for mu in mu_blocks])

    # best item in each block
    leader = item_rates.argmax(1)

    # best item on average over the experiment
    a_avg = item_rates.mean(0).argmax()

    # best item at the end
    a_now = leader[-1]
    print(f"{title}\n  leader by block: {leader.tolist()} | a*_avg = item {a_avg} | a*_now = item {a_now}")

    runs = make_method_list(grids, best_params, T_run, K, divisors)
    results = {}
    for run in runs:
        results[run["label"]] = run_drift(run["label"], run["cls"], blocks, T_run,
                                          R=R, K=K, n=n, CHECK=CHECK, rng=rng, **run["settings"])
        print(f"  {run['label']}: done in {results[run['label']]['seconds']:.0f}s")

    # Create the summary table.
    table = summary_table(runs, results, a_avg, a_now, R)

    # index name
    table.index.name = "Method"

    # Display the results as a formatted table.
    display(
        table.style.format({
            "clicks vs even split (%)": "{:+.2f}%",
            "final cumulative regret": "{:,.2f}",
            "std error of regret": "{:,.2f}",
            "P(identify best item on avg)": "{:.2f}",
            "P(identify best item at end)": "{:.2f}",
            "top-3 exposure share": "{:.2f}",
            "compute time (s)": "{:.2f}"
        })
    )

    # Create the results folder if it does not exist.
    results_folder = Path("results")
    results_folder.mkdir(exist_ok=True)

    # Generate a filename from the scenario title.
    file_name = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")

    # Export the summary table to CSV.
    csv_path = results_folder / f"{file_name}.csv"
    table.to_csv(csv_path)

    print(f"Summary exported to {csv_path}")

    # Plot the scenario results.
    plot_scenario(title, runs, results, leader, T_run, CHECK)

    return results, table
