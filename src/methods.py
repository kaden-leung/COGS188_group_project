import time
import numpy as np

# set rng and context
rng = np.random.default_rng(1)
X = None

def set_rng(seed):
    global rng
    rng = np.random.default_rng(seed)

def set_context(features):
    global X
    X = features

def top3(score):
    # the 3 highest-scoring items in each row, best first (they go to positions 1, 2, 3). ties are broken at random.
    score = score + 1e-9 * rng.random(score.shape)
    idx = np.argpartition(-score, 3, axis=1)[:, :3]
    order = np.argsort(-np.take_along_axis(score, idx, 1), axis=1)
    return np.take_along_axis(idx, order, 1)

# create the bandits and A/B testing functions
class Base:

    # track impressions and clicks for each item across the trials
    def __init__(self, R, K, T):

        # initialize repetitions, arms/items, and trials/rounds
        self.R = R 
        self.K = K 
        self.T = T

        self.rows = np.arange(R)[:, None]
        self.shown = np.zeros((R, K))

        self.clicked = np.zeros((R, K))

    def update(self, items, clicks, u):

        # update impressions and click counts
        self.shown[self.rows, items] += 1
        self.clicked[self.rows, items] += clicks

    def rate(self):

        # calc the observed click rate for each item
        return self.clicked / np.maximum(self.shown, 1)
    
    def best_guess(self):

        # return the item with the highest observed click rate
        return self.rate().argmax(1)

class ABTest(Base):

    # fixed test: every item gets equal traffic for explore_frac of the trials, then the 3 best are displayed to every customer. 
    def __init__(self, R, K, T, explore_frac=0.2):

        # initialize the shared tracking vars
        super().__init__(R, K, T) 
        
        self.t_end = int(explore_frac * T) 
        self.final = None

    def choose(self, t, u):

        # random exploration
        if t < self.t_end:
            random_scores = rng.random((self.R, self.K))
            return top3(random_scores)

        # select the three best performers
        if self.final is None:
            click_rates = self.rate()
            self.final = top3(click_rates)
        
        return self.final

    def best_guess(self):
        return self.rate().argmax(1) if self.final is None else self.final[:, 0]

class EpsilonGreedy(Base):
    
    # with probability epsilon show a random slate/explore, otherwise pick the greedy option
    def __init__(self, R, K, T, eps=0.1):
        super().__init__(R, K, T) 
        self.eps = eps

    def choose(self, t, u):

        # explore at random
        explore = rng.random(self.R) < self.eps

        # score the random items
        random_scores = rng.random((self.R, self.K))
        random_items = top3(random_scores)

        # find the items with the highest observed clicks
        click_rates = self.rate()
        best_items = top3(click_rates)

        # choose random or best items depending on exploration
        selected_items = np.where(explore[:,None], random_items, best_items)

        return selected_items

class Optimistic(Base):
    
    # use optimistic initial click estimates
    def __init__(self, R, K, T, p0=0.02, weight=100):
        super().__init__(R, K, T)

        self.p0 = p0 
        self.w = weight

    def estimate(self):

        # initial assumed clicks
        initial_clicks = self.p0 * self.w

        # combine them with actual observations
        total_clicks = self.clicked + initial_clicks
        total_impressions = self.shown + self.w

        return total_clicks / total_impressions

    def choose(self, t, u):
        return top3(self.estimate())
    
    def best_guess(self):
        return self.estimate().argmax(1)

class UCB(Base):
    
    # upper conf bound: select using click rate + exploration bonus
    def __init__(self, R, K, T, c=0.05):
        super().__init__(R, K, T)
        self.c = c

    def score(self, t):

        # calculate the exploration bonus
        bonus = self.c * np.sqrt(np.log(t + 2) / np.maximum(self.shown, 1e-9))

        # calc the observed click rate
        click_rates = self.rate()
        
        # combine click rate and exploration bonus
        scores = click_rates + bonus

        # give unseen items very high scores
        scores = np.where(self.shown == 0, 1e9, scores)

        return scores

    def choose(self, t, u):
        return top3(self.score(t))
    
    def best_guess(self):
        return self.rate().argmax(1)

class Thompson(Base):
    
    # select items using sampled click rates from Beta posteriors
    def __init__(self, R, K, T, a0=1, b0=1):
        super().__init__(R, K, T)
        self.a0 = a0
        self.b0 = b0

    def choose(self, t, u):

        # calculate posterior params
        alpha = self.a0 + self.clicked
        beta = self.b0 + self.shown - self.clicked

        # sample the potential click rates
        sampled_rates = rng.beta(alpha, beta)

        # select the three highest samples
        return top3(sampled_rates)
    
    def best_guess(self):

        # calc the posterior mean
        alpha = self.a0 + self.clicked
        beta = self.b0 + self.shown - self.clicked

        posterior_mean = alpha / (alpha + beta)

        return posterior_mean.argmax(axis=1)

class Gradient(Base):
    # update item pref using gradient-based learning
    def __init__(self, R, K, T, alpha=0.5):
        super().__init__(R, K, T) 
        
        self.alpha = alpha
        self.H = np.zeros((R, K)) 
        self.baseline = np.zeros(R) 
        self.count = 0

    def choose(self, t, u):
        
        # sample three items based on their prefs
        noise = rng.gumbel(size=self.H.shape)
        scores = self.H + noise
        return top3(scores)
    
    def update(self, items, clicks, u):

        super().update(items, clicks, u)

        # calc softmax probs
        prefs = self.H - self.H.max(axis=1, keepdims=True)
        probs = np.exp(prefs)
        probs /= probs.sum(axis=1, keepdims=True)

        # calc the advantage relative to the baseline
        advantage = clicks - self.baseline[:, None]

        # update prefs of all items
        total_advantage = advantage.sum(axis=1, keepdims=True)
        self.H -= self.alpha * probs * total_advantage

        self.H[self.rows, items] += self.alpha * advantage

        # update avg reward baseline
        self.count += 1
        avg_reward = clicks.mean(axis=1)
        self.baseline += (avg_reward - self.baseline) / self.count

    def best_guess(self):
        return self.H.argmax(1)

class LinUCB(Base):

    # use shopper context and ridge regression to select the items
    def __init__(self, R, K, T, alpha=0.05):
        super().__init__(R, K, T)

        self.alpha = alpha
        self.d = X.shape[1]

        # inverse covariance matrix for each rep and item
        self.Ainv = np.tile(np.eye(self.d), (R, K, 1, 1))
        self.b = np.zeros((R, K, self.d))

    def choose(self, t, u):

        # get the context from shopper
        x = X[u]

        # estimate the regression coefs
        Ax = np.einsum("rkde,re->rkd", self.Ainv, x)

        # calculate the expected rewards
        mean = np.einsum("rkd,rkd->rk", Ax, self.b)

        # calc the uncertainty bonus
        uncertainty = np.einsum("rd,rkd->rk", x, Ax)
        bonus = self.alpha * np.sqrt(np.maximum(uncertainty, 0))
        return top3(mean + bonus)
    
    def update(self, items, clicks, u):

        super().update(items, clicks, u)

        # get the context
        x = X[u]

        # get the inv matrices for selected items
        A = self.Ainv[self.rows, items]

        # calc A inverse multiplied by the context
        Ax = np.einsum("rjde,re->rjd", A, x)

        # calc the denom for Sherman-Morrison update
        denom = 1 + np.einsum("rd,rjd->rj", x, Ax)

        # update the inverse matrices
        num = np.einsum("rjd,rje->rjde", Ax, Ax)

        self.Ainv[self.rows, items] = (A - num / denom[..., None, None])

        # update the reward-weighted context vectors
        self.b[self.rows, items] += clicks[..., None] * x[:, None, :]
