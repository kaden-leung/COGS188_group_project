# import libraries
import numpy as np
import time
from src import methods

# simulator function
def run(name, cls, T, R, n, mu, best_value, best_item, CHECK, seed=1, phases=None, **params):
    
    
    """Simulate R independent experiments of T trials for one method."""

    # initialize RNGs
    methods.set_rng(seed)
    noise = np.random.default_rng(seed + 10_000)

    # pre-generate shoppers for every rep and round
    shopper_rng = np.random.default_rng(seed + 20_000)
    u_all = shopper_rng.integers(0, n, size=(R, T))

    # set up preference phases
    if phases is None:
        phases = [(mu, best_value)]

    # initialize the bandit alg
    K = phases[0][0].shape[1]
    pol = cls(R, K, T, **params)

    # initialize performance tracking every CHECK trials
    cumul = np.zeros(R)
    regret = np.zeros((R, T // CHECK))
    guess = np.zeros((R, T // CHECK), dtype=int)
    
    start = time.perf_counter()

    # run simulations
    for t in range(T):

        # determine the current pref phase
        phase_index = t * len(phases) // T
        click_matrix, best_reward = phases[phase_index]

        # get the current shoppers
        shoppers = u_all[:, t]

        # select three items for each rep
        items = pol.choose(t, shoppers)

        # retrieve the true click probs
        click_probs = click_matrix[shoppers[:, None], items, np.arange(3)]

        # sim clicks
        random_values = noise.random((R, 3))
        clicks = (random_values < click_probs).astype(float)

        # update bandit obs
        pol.update(items, clicks, shoppers)

        
        # calculate cumulative regret
        optimal_reward = best_reward[shoppers]
        actual_reward = click_probs.sum(axis=1)

        cumul += optimal_reward - actual_reward

        # save at regular intervals
        if (t + 1) % CHECK == 0:
            checkpoint = t // CHECK

            regret[:, checkpoint] = cumul
            guess[:, checkpoint] = pol.best_guess()

    # calculate item exposure shares
    shown = getattr(pol, "exposure", pol.shown)

    total_shown = shown.sum(axis=1, keepdims=True)
    exposure_share = shown / total_shown

    # sort the exposure shares from high to low
    sorted_share = np.sort(exposure_share, axis=1)[:, ::-1]

    # calc the final performance metrics
    p_identify = (guess == best_item).mean(axis=0)
    top3_share = sorted_share[:, :3].sum(axis=1).mean()
    runtime = time.perf_counter() - start

    return {"name": name,
            "regret": regret,
            "guess": guess,
            "p_identify": p_identify,
            "top3_share": top3_share,
            "seconds": runtime
        }