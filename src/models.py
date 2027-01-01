"""All learned clinical-domain predictors are XGBoost regressors."""
from itertools import product
import numpy as np
from xgboost import XGBRegressor


def hyper_grid(config):
    h = config["hpo"]
    names = ("learning_rate","max_depth","reg_lambda")
    native = [dict(zip(names,row)) for row in product(*(h[n] for n in names))]
    Z = np.array([[p[n] for n in names] for p in native],float)
    if not np.isfinite(Z).all() or np.any(Z[:,[0,2]] <= 0):
        raise ValueError("Log hyperparameters must be finite and positive")
    Z[:,[0,2]] = np.log10(Z[:,[0,2]])
    if np.any(np.ptp(Z,axis=0)==0):
        raise ValueError("Each optimized dimension needs at least two distinct levels")
    Z = (Z-Z.min(axis=0))/np.ptp(Z,axis=0)
    return native,Z


def fit_models(config, params, X, Y):
    h=config["hpo"]
    return [XGBRegressor(**params, n_estimators=h["n_estimators"],
                         objective="reg:squarederror", tree_method="hist",
                         colsample_bytree=1., n_jobs=1,
                         random_state=h["model_seed"], verbosity=0).fit(X,Y[:,j])
            for j in range(2)]


def predict(models,X):
    return np.column_stack([models[0].predict(X),np.clip(models[1].predict(X),0,1)])


def metrics(Y,pred):
    a,b=np.sqrt(np.mean((Y-pred)**2,axis=0))
    return {"rmse_U":float(a),"rmse_H":float(b),"loss":float((a+b)/2)}


def evaluator(config, native, train, val):
    """Cache deterministic fits, never share a search history or use test data."""
    cache={}
    def evaluate(i):
        if i not in cache:
            models=fit_models(config,native[i],*train)
            cache[i]=metrics(val[1],predict(models,val[0]))
        return cache[i]
    return evaluate,cache
