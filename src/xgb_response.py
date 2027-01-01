"""XGBoost response models trained exclusively on simulated CNS trial data."""
from itertools import product
import numpy as np
from .simulator import individual_response, population_rates
from .belief import from_numeric

FEATURES = ("D", "n", "clearance_rate", "group_B")


def make_trial(config, grid, count, seed):
    """One randomized regimen per independent virtual individual.
    Clearance is assumed observed exactly in this proof of concept.
    """
    rng = np.random.default_rng(seed)
    sim = config["simulation"]
    X, Y = [], []
    for _ in range(count):
        group = ["A","B"][int(rng.integers(2))]
        k = sim["groups"][group]["median_rate"] * np.exp(sim["rate_dispersion"]*rng.normal())
        candidate = grid.candidates[int(rng.integers(len(grid)))]
        X.append([candidate.D, candidate.n, k, float(group=="B")])
        Y.append(individual_response(config, candidate.D, candidate.n, k))
    return np.asarray(X), np.asarray(Y)


def hyper_grid():
    """Stable 54 configurations and normalized GP features."""
    raw = list(product([.02,.08,.2], [2,4,6], [.7,1.], [.1,1.,10.]))
    Z = np.asarray(raw, float)
    Z[:, [0,3]] = np.log10(Z[:, [0,3]])
    Z = (Z-Z.min(axis=0))/(Z.max(axis=0)-Z.min(axis=0))
    params = [dict(learning_rate=a,max_depth=b,colsample_bytree=c,reg_lambda=d) for a,b,c,d in raw]
    return params, Z


def hyper_belief(Z):
    # Predeclared generic learning-rate/depth intuition (not from validation).
    mode = np.log10(.08/.02)/np.log10(.2/.02)
    return from_numeric(np.exp(-.5*((Z[:,0]-mode)/.30)**2-.5*((Z[:,1]-.5)/.35)**2), .5)


def fit_models(params, X, Y, seed):
    from xgboost import XGBRegressor
    models = []
    for j in range(2):
        model = XGBRegressor(**params, n_estimators=100, objective="reg:squarederror",
                             tree_method="hist", n_jobs=1, random_state=seed, verbosity=0)
        model.fit(X, Y[:,j])
        models.append(model)
    return models


def predict(models, X):
    # H is a bounded index. U includes a configurable cost, so leave it unscaled.
    return np.column_stack([models[0].predict(X), np.clip(models[1].predict(X), 0, 1)])


def metrics(y, pred):
    rmse = np.sqrt(np.mean((y-pred)**2, axis=0))
    return dict(rmse_U=float(rmse[0]), rmse_H=float(rmse[1]), loss=float(rmse.mean()))


def make_hpo_evaluator(params, Xtrain, Ytrain, Xval, Yval, seed):
    """Train on training set only, validation objective = -mean(RMSE)."""
    cache = {}
    def evaluate(i):
        if i not in cache:
            models = fit_models(params[i], Xtrain, Ytrain, seed)
            cache[i] = metrics(Yval, predict(models,Xval))
        return {"U": -cache[i]["loss"], **cache[i]}
    return evaluate, cache


def population_predictions(models, config, grid, group):
    sim = config["simulation"]
    k = population_rates(sim["groups"][group]["median_rate"],
                         sim["rate_dispersion"], sim["n_quantiles"])
    N, J = len(grid), len(k)
    X = np.column_stack([np.repeat(grid.raw[:,0], J), np.repeat(grid.raw[:,1], J),
                         np.tile(k,N), np.full(N*J,float(group=="B"))])
    return predict(models,X).reshape(N,J,2).mean(axis=1)


def dose_belief(pred, limit, alpha=.5, penalty=2.):
    """Numeric landscape: preference for utility and against predicted violation.
    No feasibility claim; the GP on actual queried simulations models feasibility.
    """
    return from_numeric(pred[:,0] - penalty*np.maximum(pred[:,1]-limit,0), alpha)
