"""One study: tune XGBoost with random search, EI and the official HapBO engine."""
import argparse
import csv
import json
import time
import importlib.metadata
from pathlib import Path
import numpy as np
import sys

PATH=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(PATH))

from src import problem, models, knowledge
from src.upstream import BayesianOptimization, CandidateSampler, ExpectedImprovement, REVISION

def write_csv(path, rows):
    with Path(path).open("w",encoding="utf-8",newline="") as fd:
        writer=csv.DictWriter(fd,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def episode(config,Z,evaluate,method,seed,initial,prior=None,alpha=0.):
    """Thin experimental wrapper: all BO mathematics and ask/tell are upstream."""
    h=config["hpo"]
    if not 1<=len(initial)<=h["budget"]<=len(Z):
        raise ValueError("Invalid budget")
    sampler=CandidateSampler(Z,random_state=seed)
    mask=np.zeros(len(Z),bool)
    bo=None if method=="uniform" else BayesianOptimization(
        Z,initial_indices=initial,n_initial=len(initial),random_state=seed,
        length_scale=h["gp_length_scale"],signal_variance=h["gp_signal_variance"],
        noise_variance=h["gp_noise_variance"],normalize_y=False,
        kernel="matern52",acquisition="expected-improvement",maximize=True,
        prior=prior,alpha=alpha)
    rows=[];best=float("inf")
    for t in range(h["budget"]):
        raw_ei=shaped=None
        if bo is None:
            i=initial[t] if t<len(initial) else sampler.random(mask)
        else:
            i,_=bo.ask()
            if bo.last_scores_ is not None:
                mu,std=bo.surrogate.predict(Z)
                ei=ExpectedImprovement(xi=0.,alpha=0.).score(
                    mu,std,best_value=-best,excluded_mask=mask)
                raw_ei=float(ei[i]);shaped=float(bo.last_scores_[i])
        if mask[i]:
            raise RuntimeError("Duplicate HPO query")
        loss=evaluate(i)["loss"]
        if not np.isfinite(loss):
            raise ValueError("Non-finite validation loss")
        if bo is not None:
            bo.tell(i,-loss)  # maximize negative RMSE
        mask[i]=True;best=min(best,loss)
        rows.append({"method":method,"seed":seed,"query":t+1,"index":i,
                     "loss":loss,"best_loss":best,"raw_ei":raw_ei,"shaped_ei":shaped})
    return rows


def run(config,out,prior_file=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    (out/"config.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    manifest={"status":"running","synthetic_only":True,"upstream_revision":REVISION,
              "versions":{**{p:importlib.metadata.version(p) for p in ("numpy","scipy","jsonschema")},
                          "xgboost":__import__("xgboost").__version__}}
    def save():
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    save()
    try:
        native,Z=models.hyper_grid(config)
        label,doc,raw,pi,alpha,archive=knowledge.load(config,native,prior_file)
        manifest.update(prior_source=label,alpha=alpha,elicitation_calls=archive["calls"] if archive else 0,
                        in_loop_llm_calls=0,elicitation_usage=archive.get("usage") if archive else None)
        (out/"psl.json").write_text(json.dumps(doc,indent=2),encoding="utf-8")
        if archive is not None:
            (out/"prior_archive.json").write_text(json.dumps(archive,indent=2),encoding="utf-8")
        write_csv(out/"prior_map.csv",[dict(index=i,**p,pi_compiled=float(raw[i]),pi_used=float(pi[i]))
                                      for i,p in enumerate(native)])

        sizes,seeds=config["data"]["sizes"],config["data"]["seeds"]
        if len(sizes)!=3 or len(seeds)!=3 or len(set(seeds))!=3 or min(sizes)<2:
            raise ValueError("Three nonempty independent splits required")
        train,val,test=[problem.trial(config,n,s) for n,s in zip(sizes,seeds)]
        evaluate,cache=models.evaluator(config,native,train,val)
        h=config["hpo"]
        if not 1<=h["initial"]<=h["budget"]<=len(native) or not h["seeds"] or len(set(h["seeds"]))!=len(h["seeds"]):
            raise ValueError("Invalid HPO design")
        methods=("uniform","ei",label); rows=[];selected={};hpo_start=time.perf_counter()
        for seed in h["seeds"]:
            initial=np.random.default_rng(seed).choice(len(native),h["initial"],replace=False).tolist()
            for method in methods:
                trajectory=episode(config,Z,evaluate,method,seed,initial,
                                   raw if method==label else None,alpha if method==label else 0.)
                rows.extend(trajectory)
                if seed==h["seeds"][0]:  # predeclared, never select by test
                    selected[method]=min(trajectory,key=lambda r:r["loss"])["index"]
        manifest["hpo_wall_seconds"]=time.perf_counter()-hpo_start
        write_csv(out/"hpo.csv",rows)
        finals=[r for r in rows if r["query"]==h["budget"]]
        summary=[{"method":m,"mean_best_validation_loss":float(np.mean([r["best_loss"] for r in finals if r["method"]==m])),
                  "seed_count":len(h["seeds"]),"query_budget":h["budget"]} for m in methods]
        write_csv(out/"hpo_summary.csv",summary)

        # Refit one predetermined trajectory's winner per strategy. Test is held out.
        X=np.vstack([train[0],val[0]]);Y=np.vstack([train[1],val[1]])
        test_rows=[];choices=[];maps=[];limit=config["simulation"]["high_exposure_max"]
        g=problem.regimen_grid()
        for method in methods:
            idx=selected[method]
            fitted=models.fit_models(config,native[idx],X,Y)
            score=models.metrics(test[1],models.predict(fitted,test[0]))
            test_rows.append({"method":method,"index":idx,**native[idx],**score})
            if method==label:
                for k,model in zip(("U","H"),fitted):
                    model.save_model(out/f"xgb_{k}.json")
            for group in problem.GROUPS:
                features,N,J=problem.population_features(config,group)
                pred=problem.group_average(models.predict(fitted,features),N,J)
                choice=problem.candidate_choice(pred,limit)
                # Retrospective audit only, after prediction-based choice is locked.
                truth=problem.group_average(problem.responses(features,config),N,J)
                oracle=problem.candidate_choice(truth,limit)
                row={"method":method,"group":group,"status":"abstain" if choice is None else "chosen",
                     "quantity":None,"fractions":None,"pred_U":None,"pred_H":None,
                     "truth_U":None,"truth_H":None,"truth_feasible":None,"regret":None}
                if choice is not None:
                    d,n=g[choice];u,v=pred[choice];tu,th=truth[choice]
                    row.update(quantity=float(d),fractions=int(n),pred_U=float(u),pred_H=float(v),
                               truth_U=float(tu),truth_H=float(th),truth_feasible=bool(th<=limit),
                               regret=float(truth[oracle,0]-tu) if th<=limit and oracle is not None else None)
                choices.append(row)
                if method==label:
                    maps.extend({"group":group,"quantity":float(d),"fractions":int(n),
                                 "pred_U":float(u),"pred_H":float(v),"truth_U":float(tu),"truth_H":float(th)}
                                for (d,n),(u,v),(tu,th) in zip(g,pred,truth))
        write_csv(out/"test_metrics.csv",test_rows)
        write_csv(out/"dose_choices.csv",choices)
        write_csv(out/"dose_map.csv",maps)
        manifest.update(status="complete",logical_hpo_queries=len(rows),unique_hpo_configurations=len(cache),
                        training_fits=2*len(cache),refits=2*len(methods),candidate_count=len(native))
        save()
    except Exception as exc:
        manifest.update(status="failed",error=str(exc));save();raise
    print(json.dumps(manifest,indent=2))
    print("Inspect hpo_summary.csv, test_metrics.csv and dose_choices.csv.")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="configs/base.json")
    p.add_argument("--out",required=True)
    p.add_argument("--llm-prior",type=Path)
    p.add_argument("--quick",action="store_true")
    args=p.parse_args()
    c=json.loads(Path(args.config).read_text(encoding="utf-8"))
    if args.quick:
        c["hpo"].update(seeds=c["hpo"]["seeds"][:1],budget=4)
        c["data"]["sizes"]=[200,100,100]
    run(c,args.out,args.llm_prior)

if __name__=="__main__":
    main()
