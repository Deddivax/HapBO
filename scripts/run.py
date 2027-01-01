"""Run simulated CNS response-model HPO, then constrained dose exploration."""
import argparse
import hashlib
import importlib.metadata
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import domain, simulator, belief, xgb_response, loop, gp, policy



def run(config, out, dose_seeds):
    out = Path(out)
    xs = config["xgb"]
    if len(xs["trial_sizes"]) != 3 or min(xs["trial_sizes"]) < 2 or len(xs["trial_seeds"]) != 3 or len(set(xs["trial_seeds"])) != 3:
        raise ValueError("Three nonempty independent trial splits required")
    if len(set(dose_seeds)) != len(dose_seeds) or not dose_seeds:
        raise ValueError("Require unique dose seeds")
    if xs["selected_seed"] not in xs["hpo_seeds"] or len(set(xs["hpo_seeds"])) != len(xs["hpo_seeds"]):
        raise ValueError("Invalid HPO seeds")
    out.mkdir(parents=True, exist_ok=False)
    (out/"config_snapshot.json").write_text(json.dumps(config,indent=2))
    manifest = dict(status="running", dose_seeds=dose_seeds, source="synthetic_only",
                    versions={p: importlib.metadata.version(p) for p in ["numpy","scipy","pandas","pydantic"]})

    def save_manifest():
        (out/"manifest.json").write_text(json.dumps(manifest,indent=2))
    save_manifest()
    try:
        g = domain.build_grid(config["domain"])
        Xs, Ys = zip(*(xgb_response.make_trial(config,g,n,s) for n,s in zip(config["xgb"]["trial_sizes"],config["xgb"]["trial_seeds"])))
        xtr,xva,xte = Xs
        ytr,yva,yte = Ys
        xs = config["xgb"]
        params,Z = xgb_response.hyper_grid()
        pd.DataFrame(params).rename_axis("index").to_csv(out/"hyper_grid.csv")
        evaluate, cache = xgb_response.make_hpo_evaluator(params,xtr,ytr,xva,yva,xs["model_seed"])
        hpo_start=time.perf_counter()
        hpo_records, hpo_decisions = [], []
        chosen = None
        for seed in xs["hpo_seeds"]:
            initial = [int(np.random.default_rng(seed).integers(len(Z)))]
            for method in ("uniform","ei","hapbo_hpo"):
                b = xgb_response.hyper_belief(Z) if method=="hapbo_hpo" else None
                r,d = loop.run_episode(Z,evaluate,xs["hpo_surrogate"],initial,xs["hpo_budget"],seed,method,b)
                hpo_records.extend(dict(seed=seed,method=method,**row) for row in r)
                hpo_decisions.extend(dict(seed=seed,method=method,**row) for row in d)
                if seed==xs["selected_seed"] and method=="hapbo_hpo":
                    chosen = max(r,key=lambda row:row["U"])["index"]
        if chosen is None:
            raise ValueError("Predeclared selection seed missing")
        pd.DataFrame(hpo_records).to_csv(out/"hpo_steps.csv",index=False)
        pd.DataFrame(hpo_decisions).to_csv(out/"hpo_decisions.csv",index=False)
        hpo_seconds=time.perf_counter()-hpo_start
        models = xgb_response.fit_models(params[chosen],np.vstack([xtr,xva]),np.vstack([ytr,yva]),xs["model_seed"])
        test_pred = xgb_response.predict(models,xte)
        test_report = {"chosen_index":chosen,"params":params[chosen],"validation_loss":cache[chosen]["loss"],
                       "test":xgb_response.metrics(yte,test_pred),
                       "constant_baseline_test":xgb_response.metrics(yte,np.tile(np.vstack([ytr,yva]).mean(axis=0),(len(yte),1))),
                       "test_by_group":{group:xgb_response.metrics(yte[xte[:,3]==j],test_pred[xte[:,3]==j]) for j,group in enumerate(["A","B"])},
                       "logical_queries":len(hpo_records),"unique_hpo_configurations_trained":len(cache),
                       "hpo_model_fits":2*len(cache),"final_refits":2,"hpo_seconds":hpo_seconds}
        (out/"xgb_report.json").write_text(json.dumps(test_report,indent=2))
        for model,target in zip(models,["U","H"]):
            model.save_model(out/f"xgb_{target}.json")
        # No test metric is used to tune model, belief or optimization.
        limit=config["constraints"]["high_exposure_max"]
        expert={group:belief.compile_group_belief(g,config,group) for group in ["A","B"]}
        dose_start=time.perf_counter()
        predictions={group:xgb_response.population_predictions(models,config,g,group) for group in ["A","B"]}
        learned={group:xgb_response.dose_belief(predictions[group],limit,xs["dose_alpha"],xs["dose_penalty"]) for group in predictions}
        landscapes=[]
        for group in predictions:
            for i,c in enumerate(g.candidates):
                landscapes.append(dict(group=group,index=i,candidate_id=c.candidate_id,D=c.D,n=c.n,
                    pred_U=predictions[group][i,0],pred_H=predictions[group][i,1],
                    pi_expert=expert[group].pi[i],pi_xgb=learned[group].pi[i]))
        pd.DataFrame(landscapes).to_csv(out/"landscapes.csv",index=False)
        steps,decisions=[],[]
        exp=config["experiment"]
        for gi,group in enumerate(exp["groups"]):
            sim=simulator.make_group_simulator(config,group)
            def dose_eval(i):
                return sim(g.candidates[i])
            other="B" if group=="A" else "A"
            cards={"hapbo_group":expert[group],"hapbo_swapped":expert[other],
                   "hapbo_xgb":learned[group],"belief_only":expert[group]}
            for seed in dose_seeds:
                rng=np.random.default_rng(np.random.SeedSequence([seed,gi]))
                ref=domain.resolve_candidate(g,i=config["constraints"]["reference"]["i"],n=config["constraints"]["reference"]["n"]).candidate_id-1
                pool=np.delete(np.arange(len(g)),ref)
                initial=[ref,*rng.choice(pool,exp["initial_design_size"]-1,replace=False).tolist()]
                for method in exp["methods"]:
                    r,d=loop.run_episode(g.normalized,dose_eval,config["surrogate"],initial,exp["budget"],seed,
                                    method,cards.get(method),limit)
                    steps.extend(dict(group=group,seed=seed,method=method,candidate_id=row["index"]+1,**row) for row in r)
                    decisions.extend(dict(group=group,seed=seed,method=method,**row) for row in d)
        pd.DataFrame(steps).to_csv(out/"dose_steps.csv",index=False)
        pd.DataFrame(decisions).to_csv(out/"dose_decisions.csv",index=False)
    except Exception as exc:
        manifest.update(status="failed",error=str(exc));save_manifest()
        raise
    manifest.update(status="complete",hpo_queries=len(hpo_records),dose_queries=len(steps),dose_seconds=time.perf_counter()-dose_start)
    manifest["config_sha256"]=hashlib.sha256((out/"config_snapshot.json").read_bytes()).hexdigest()
    save_manifest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/base.json")
    parser.add_argument("--out",required=True)
    parser.add_argument("--dose-seeds",type=int,default=10)
    parser.add_argument("--quick",action="store_true",help="Small HPO/debug campaign")
    a=parser.parse_args()
    c=json.loads(Path(a.config).read_text())
    if a.quick:
        c["xgb"]["hpo_seeds"]=[c["xgb"]["selected_seed"]]
        c["xgb"]["hpo_budget"]=4
        c["xgb"]["trial_sizes"]=[200,100,100]
    if a.dose_seeds <1:
        parser.error("--dose-seeds must be positive")
    run(c,a.out,list(range(c["experiment"]["seeds"]["start"],c["experiment"]["seeds"]["start"]+a.dose_seeds)))

if __name__=="__main__":
    main()
