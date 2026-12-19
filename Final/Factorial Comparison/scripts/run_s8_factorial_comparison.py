#!/usr/bin/env python3
"""Complete the fixed-parameter arms of S7's 2x2 design, without modifying S7."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path
import fcntl

import run_s7_extended_dataset as s7
import numpy as np
import pandas as pd

ROOT = Path(".")
S7 = ROOT / "results/s7_extended_dataset"
OUT = ROOT / "results/s8_factorial_comparison"
REG = ROOT / "results/hyperparameter_optimization/s6/candidate_registry.csv"
KEYS = ["group", "model", "horizon", "seed"]
METRICS = ["MAE", "RMSE", "Max_Error", "Bias", "fit_seconds"]
HORIZONS = (10, 20, 30, 40)
GROUPS = ("A", "B")
STOCH = set(s7.STOCHASTIC)
DET = set(s7.DETERMINISTIC)

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def sha(path):
    return s7.sha256_file(path)

def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))

def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    tmp.replace(path)

def preflight():
    selected, datasets, config = s7.load_prepared()
    old = pd.read_csv(S7 / "repeated_metrics.csv")
    reg = pd.read_csv(REG)
    mask = (reg.stage.eq("s6-a") & reg.source.eq("Lavoisier")
            & reg.feature_count.eq(3)
            & reg.baseline_candidate.astype(str).str.lower().eq("true"))
    base = reg.loc[mask].copy()
    models = STOCH | DET
    expected_configs = {(m,h) for m in models for h in HORIZONS}
    require(len(base)==44 and set(zip(base.model,base.horizon_min))==expected_configs,
            "Baseline registry is not exactly 44 configurations.")
    require(len(selected)==44 and set(zip(selected.model,selected.horizon_min))==expected_configs,
            "Selected registry mismatch.")
    fixed = {(r.model,int(r.horizon_min)):json.loads(r.candidate_config_json)
             for r in base.itertuples()}
    tuned = {(r.model,int(r.horizon_min)):json.loads(r.selected_parameters_json)
             for r in selected.itertuples()}
    require(len(old)==5640 and old.status.eq("complete").all()
            and not old.duplicated(KEYS).any(), "S7 records incomplete or duplicated.")
    require(np.isfinite(old[METRICS].to_numpy(float)).all(), "Nonfinite S7 metrics.")
    expected_groups = {(g,m,h) for g in GROUPS for m in models|{"Persistence"} for h in HORIZONS}
    require(set(zip(old.group,old.model,old.horizon))==expected_groups, "S7 group coverage mismatch.")
    for (g,m,h), rows in old.groupby(["group","model","horizon"]):
        seeds = set(rows.seed.astype(int))
        require(seeds==set(range(100)) if m in STOCH else len(seeds)==1,
                f"Seed mismatch: {g}/{m}/{h}")
        train, test = datasets[(int(h),g)],datasets[(int(h),"test")]
        require(rows.training_samples.eq(len(train)).all() and rows.test_samples.eq(len(test)).all(),
                f"Sample count mismatch: {g}/{m}/{h}")
        require(rows.data_hash.eq(s7.frame_hash(train,test,int(h))).all(),
                f"Data hash mismatch: {g}/{m}/{h}")
        params = tuned[(m,int(h))] if m!="Persistence" else {}
        require(all(json.loads(x)==params for x in rows.actual_parameters_json),
                f"Selected parameters mismatch: {g}/{m}/{h}")
    # No new evaluation data; only read and reuse the exact verified S7 data.
    files = [REG,S7/"repeated_metrics.csv",S7/"prepared_s7.npz",
             S7/"experiment_manifest.csv",Path(s7.__file__),Path(__file__)]
    hashes = {str(p):sha(p) for p in files}
    for p,digest in config.get("source_hashes",{}).items():
        require(sha(p)==digest,f"Source data changed: {p}")
        hashes[p]=digest
    manifest = {"input_hashes":hashes,"fixed_parameters":
                {f"{m}/{h}":p for (m,h),p in fixed.items()},
                "test":"Identical to S7; November 2026 retrospective holdout",
                "seed_policy":"Exactly the recorded S7 seed for each model/group/horizon",
                "new_fits":5632,"s7_reused_records":5640}
    path = OUT/"run_manifest.json"
    if path.exists():
        require(json.loads(path.read_text())==manifest,"S8 manifest differs; do not mix runs.")
    else:
        save_json(path,manifest)
    base.to_csv(OUT/"fixed_parameters.csv",index=False)
    jobs = old[old.model.ne("Persistence")].sort_values(KEYS).reset_index(drop=True)
    require(len(jobs)==5632,"Unexpected number of fixed-parameter jobs.")
    print("PASS: 44 fixed configurations; 5640 verified S7 records; 5632 new fits.",flush=True)
    return datasets,fixed,old,jobs

def run(datasets,fixed,jobs):
    cp = OUT/"checkpoints"
    cp.mkdir(exist_ok=True)
    start = time.monotonic()
    new = 0
    for i,r in enumerate(jobs.itertuples(index=False),1):
        g,m,h,seed = r.group,r.model,int(r.horizon),int(r.seed)
        params = fixed[m,h]
        signature = canonical([g,m,h,seed,r.data_hash,params])
        key = hashlib.sha256(signature.encode()).hexdigest()
        path = cp/f"{key}.json"
        predpath = cp/f"{key}.npz"
        train,test = datasets[h,g],datasets[h,"test"]
        if path.exists():
            rec=json.loads(path.read_text())
            require(rec["key"]==key and rec["signature"]==signature and rec["status"]=="complete",
                    f"Invalid checkpoint: {path}")
            require(predpath.exists(),f"Missing prediction checkpoint: {predpath}")
            with np.load(predpath) as a:
                require(np.array_equal(a["actual"],test.target_temp.to_numpy(dtype=np.float64))
                        and np.array_equal(a["target_time"],test.target_time.astype("int64").to_numpy()),
                        f"Checkpoint targets differ: {path}")
                actual_metrics=s7.metrics(a["actual"],a["prediction"])
            require(all(np.isclose(rec[k],v,rtol=1e-10,atol=1e-10)
                        for k,v in actual_metrics.items()),f"Checkpoint metrics differ: {path}")
            continue
        t = time.perf_counter()
        pred,fit,_ = s7.train_predict(m,params,train,test,seed)
        actual = test.target_temp.to_numpy(dtype=np.float64)
        scores = s7.metrics(actual,pred)
        record = {"key":key,"signature":signature,"group":g,"model":m,"horizon":h,
                  "seed":seed,"data_hash":r.data_hash,"actual_parameters_json":canonical(params),
                  "training_samples":len(train),"test_samples":len(test),"fit_seconds":float(fit),
                  "wall_seconds":time.perf_counter()-t,"status":"complete",**scores}
        tmp=predpath.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,actual=actual,prediction=pred,
                                target_time=test.target_time.astype("int64").to_numpy(),
                                input_time=test.input_time.astype("int64").to_numpy())
        tmp.replace(predpath)
        save_json(path,record)
        new+=1
        if new==1 or i%25==0 or i==len(jobs):
            print(f"completed={i}/{len(jobs)} new={new} last={g}/{m}/{h}/seed{seed} "
                  f"elapsed={time.monotonic()-start:.1f}s",flush=True)

def summarize(old,jobs):
    records=[json.loads(p.read_text()) for p in (OUT/"checkpoints").glob("*.json")]
    fixed=pd.DataFrame(records)
    require(len(fixed)==5632 and not fixed.duplicated(KEYS).any(),"Fixed runs incomplete.")
    require(set(map(tuple,fixed[KEYS].to_numpy()))==set(map(tuple,jobs[KEYS].to_numpy())),
            "Fixed run identity mismatch.")
    require(np.isfinite(fixed[METRICS].to_numpy(float)).all(),"Nonfinite fixed metrics.")
    fixed.to_csv(OUT/"fixed_repeated_metrics.csv",index=False)
    f=fixed.assign(parameter_setting="fixed",cell=fixed.group+"1")
    o=old[old.model.ne("Persistence")].copy()
    o=o.assign(parameter_setting="optimized",cell=o.group+"2")
    allrows=pd.concat([f,o],ignore_index=True)
    allrows["result_origin"]=np.where(allrows.parameter_setting.eq("fixed"),"S8 new fits","S7 reuse")
    allrows.to_csv(OUT/"factorial_repeated_metrics.csv",index=False)
    old[old.model.eq("Persistence")].to_csv(OUT/"persistence_reference.csv",index=False)
    hs=allrows.groupby(["model","horizon","cell"])[METRICS].agg(["count","mean","std"])
    hs.columns=["_".join(x) for x in hs.columns]
    hs.reset_index().to_csv(OUT/"horizon_summary.csv",index=False)
    # Equal-weight average over four horizons, first within each actual seed.
    seedavg=allrows.groupby(["model","seed","cell"])[METRICS].mean().reset_index()
    overall=seedavg.groupby(["model","cell"])[METRICS].agg(["count","mean","std"])
    overall.columns=["_".join(x) for x in overall.columns]
    overall.reset_index().to_csv(OUT/"equal_horizon_summary.csv",index=False)
    wide=seedavg.pivot(index=["model","seed"],columns="cell",values="MAE")
    require(not wide.isna().any().any(),"Unpaired seed-level cells.")
    comparisons={"tuning_original":("A1","A2"),"tuning_extended":("B1","B2"),
                 "expansion_fixed":("A1","B1"),"expansion_optimized":("A2","B2")}
    for name,(a,b) in comparisons.items():
        wide[name+"_MAE_change"]=wide[b]-wide[a]
    wide["interaction_MAE_change"]=(wide.B2-wide.B1)-(wide.A2-wide.A1)
    wide.to_csv(OUT/"paired_seed_comparisons.csv")
    summary=wide.groupby(level="model").mean()
    for name,(a,b) in comparisons.items():
        summary[name+"_improvement_pct"]=100*(summary[a]-summary[b])/summary[a]
    summary.to_csv(OUT/"factorial_comparison.csv")
    print(summary.round(4).to_string(),flush=True)
    print("PASS: 5632 new fits + 5632 reused tuned fits; 8 reused Persistence evaluations.",flush=True)
    print("S8 COMPLETE:",OUT,flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--phase",choices=["check","run"],default="run")
    a=p.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        datasets,fixed,old,jobs=preflight()
        if a.phase=="run":
            run(datasets,fixed,jobs)
            summarize(old,jobs)

if __name__=="__main__":
    main()
