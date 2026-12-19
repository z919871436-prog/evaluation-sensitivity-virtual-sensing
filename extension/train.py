"""Single-worker reference interface. No study records are bundled."""
import argparse, csv, hashlib, json, os, pickle
from pathlib import Path
import engine
import model_ops as ops
import numpy as np
import pandas as pd
import eligibility, numerical, preparation as prep, matched
from design.protocol_rules import (CLASSES, GRID, VIEWS, SEEDS, window, nested,
    check_nested, transfer_epochs, hp_choice, selector, stop_trace)

ROOT = Path(__file__).resolve().parent
EMPTY = np.array([], dtype=np.int64)
if not __debug__:
    raise RuntimeError("Validation requires Python without -O")

def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))

def read(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def sha(p):
    s = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            s.update(b)
    return s.hexdigest()

def put(p, data):
    tmp = p.with_suffix(p.suffix+".part")
    with tmp.open("xb") as stream:
        if p.suffix == ".npy":
            np.save(stream, data, allow_pickle=False)
        elif p.suffix == ".pkl":
            pickle.dump(data, stream, protocol=5)
        else:
            stream.write(json.dumps(data, sort_keys=True, allow_nan=False, indent=2).encode())
    if p.exists():
        raise FileExistsError(p)
    tmp.rename(p)

def synthetic(folder):
    rng = np.random.default_rng(3901)
    n = 480
    t = np.arange(n)*900
    t[186:] += 2700
    x = rng.normal(size=n)
    y = .18*x + rng.normal(size=n)
    x[233] = np.nan
    y[336] = np.nan
    c = dict(family="SYNTHETIC", target="y", predictors=["x","mode"],
             numeric_predictors=["x"], cadence_seconds=900)
    put(folder/"task.json", c)
    pd.DataFrame(dict(time_s=t,x=x,mode=np.where(t%3600,"a","b"),y=y)).to_csv(
        folder/"records.csv", index=False, mode="x")

def frame(path,c):
    cats = set(c["predictors"])-set(c["numeric_predictors"])
    assert c["target"] not in c["predictors"] and set(c["numeric_predictors"]) <= set(c["predictors"])
    return pd.read_csv(path, dtype={k:str for k in cats}, keep_default_na=False,
                       na_values=[""], float_precision="round_trip")

def stage(path,c,folder):
    df = frame(path,c)
    y = df[c["target"]].to_numpy(float)
    t = df.time_s.to_numpy(float)
    ok = df[c["predictors"]].notna().all(axis=1).to_numpy() & np.isfinite(
        df[c["numeric_predictors"]].to_numpy(float)).all(axis=1)
    delta = c["cadence_seconds"]
    meta,z = eligibility.construct(t, ok, np.isfinite(y), lambda ix:y[ix], delta)
    assert meta["ARTICLE_DEVELOPMENT_ELIGIBLE"], meta["EXCLUSION_REASON_IF_ANY"]
    w = window(delta)
    hashes = {k:digest(v.astype("<i8")) for k,v in z.items()}
    for v in "RCP":
        hashes[v] = hashes[v+"_train"]
    if "endpoint_hashes" in c:
        for key,expected in c["endpoint_hashes"].items():
            assert hashes[key] == expected, (c["family"], key)
        assert hashes["F"] == c["F_hash"] and c["W_E2"] == w
        assert (meta["H_START"],meta["F_START"],meta["CALIBRATION_Q"]) == (c["H_START"],c["F_START"],c["Q"])
    c.update(W_E2=w,Q=meta["CALIBRATION_Q"],F_START=meta["F_START"])
    f = z["F"]
    spans = t[f]-t[f-w+1]
    for v in VIEWS:
        parent = z[v+"_train"] if v!="H" else z["H"]
        for o in (80,100):
            check_nested(parent, *nested(parent,o))
    put(folder/"contract.json",dict(contract=c, rows=len(t), endpoints=hashes, input_sha256=sha(path),
        future_count=len(f), nominal_span=(w-1)*delta, actual_seconds=spans.tolist()))
    put(folder/"truth.npy",y[f])
    put(folder/"truth_receipt.json",dict(truth=digest(y[f]),ids=digest(f)))
    return df.iloc[:c["F_START"]].copy(), df[c["predictors"]].copy(), z

def train_one(out,c,h,w,model,seed,name,cfg,epochs,fit,stop,score):
    assert max(fit)<len(h) and not np.intersect1d(fit,score).size
    params = prep.parameters(h,c,fit,w)
    target = h[c["target"]]
    y = (target.iloc[fit].to_numpy(float)-params["ym"])/params["ys"]
    packet = dict(train_x=prep.transform(h,fit,params),train_y=y,stop_x=prep.transform(h,stop,params),
                  score_x=prep.transform(h,score,params),score_ids=score)
    stopping = model in ("MLP","LSTM") and len(stop)>0
    job = dict(model=model, seed=seed, config=cfg, W=w, early_stop=stopping, epochs=epochs,
               run_id=name, Q=c["Q"])
    stop_y = target.iloc[stop].to_numpy(float)
    trace = []
    best = 0
    def observe(k,p):
        nonlocal best
        assert p.shape==stop_y.shape and k==len(trace)+1 and np.isfinite(p).all()
        loss = float(np.mean(abs(p-stop_y)))
        improved = not best or loss<trace[best-1]-1e-12*c["Q"]
        if improved:
            best = k
        trace.append(loss)
        return improved,k-best>=10 or k==100
    fitted,last,pred = engine.fit(job,packet,observe,params)
    if stopping:
        assert stop_trace(trace,c["Q"])==(best,last)
        restored = ops.predict(fitted,packet["stop_x"])*params["ys"]+params["ym"]
        assert np.mean(abs(restored-stop_y))==trace[best-1]
    else:
        best = epochs
        assert last==epochs
    assert pred.shape==score.shape and np.isfinite(pred).all()
    rec = dict(job=job, fit=digest(fit),stop=digest(stop),score=digest(score),params=params,
               predictions=digest(pred),best_epoch=best,epochs_run=last,trace=trace,
               native_mae=float(np.mean(abs(pred-target.iloc[score].to_numpy(float)))) if len(score) else None)
    if not len(score):
        put(out/(name+".pkl"),fitted)
        rec["weights"] = sha(out/(name+".pkl"))
    put(out/(name+".json"),rec)
    return rec

def tune(out,c,h,v,m,seeds,parent):
    records = {}
    for o in [80,100]:
        parts = nested(parent,o)
        check_nested(parent,*parts)
        for s in seeds:
            for k,cfg in enumerate(GRID[m]):
                rid = f'E1_{c["family"]}_{v}_{m}_G{k+1}_O{o}_S{s}'
                records[k,s,o] = train_one(out,c,h,4,m,s,rid,cfg,100 if m in ("MLP","LSTM") else 0,*parts)
    means = [float(np.mean([records[k,s,o]["native_mae"] for s in seeds for o in (80,100)])) for k in range(4)]
    i = hp_choice(means)
    epochs = {str(s):transfer_epochs([records[i,s,o]["best_epoch"] for o in (80,100)])
              if m in ("MLP","LSTM") else 0 for s in seeds}
    decision = dict(candidate="G"+str(i+1),config=GRID[m][i],candidate_means=means,epochs_by_seed=epochs)
    put(out/f"hp_{v}_{m}.json",decision)
    return GRID[m][i],epochs

def choose(a):
    assert a.shape==(5,3)
    return dict(B2=int(a[:,1].argmin()),B3=int(a[:,2].argmin()),
                RCP=selector(a)[0],CP=selector(a,(1,2))[0])

def build(folder,c,h,z,seeds,experiment,quick=False):
    out = folder/experiment
    out.mkdir()
    w = c["W_E2"] if experiment=="E2" else 4
    a = np.zeros((5,3))
    models = []
    for j,v in enumerate(["H"] if quick else VIEWS):
        parent = z["H"] if v=="H" else z[v+"_train"]
        val = EMPTY if v=="H" else z[v+"_valid"]
        for i,m in enumerate(["Ridge"] if quick else CLASSES):
            neural = m in ("MLP","LSTM")
            if experiment=="E1":
                cfg,epochs = tune(out,c,h,v,m,seeds[m],parent)
            else:
                cfg = dict(learning_rate=.001,weight_decay=0) if neural else {}
                epochs = {str(s):30 if neural else 0 for s in seeds[m]}
            scores = []
            for s in seeds[m]:
                label = "REFIT_" if experiment=="E1" else ""
                name = f'{experiment}_{c["family"]}_{v}_{m}_{label}S{s}'
                rec = train_one(out,c,h,w,m,s,name,cfg,epochs[str(s)],parent,EMPTY,val)
                if v=="H":
                    models.append(name)
                else:
                    scores.append(rec["native_mae"])
            if v!="H":
                a[i,j] = np.mean(scores)
    n = sum(map(len,seeds.values()))*4*(9 if experiment=="E1" else 1)
    ids = {p.stem for p in out.glob(experiment+"_*.json")}
    assert len(ids)==(9 if quick else n)
    if "endpoint_hashes" in c:
        assert ids=={r["run_id"] for r in read(ROOT/"design/jobs.csv")
                     if r["experiment"]==experiment and r["family"]==c["family"] and r["action"]=="fit"}
    selected={} if quick else choose(a)
    if experiment!="fixed":
        selected.pop("CP",None)
    result = dict(fits=len(ids),models=models,choices=selected,views=a.tolist(),partial=quick)
    put(out/"selection.json",result)
    return result

def predict(folder,x,f,expt):
    out = folder/expt
    selection = load(out/"selection.json")
    files = {}
    for name in selection["models"]:
        rec = load(out/(name+".json"))
        p = out/(name+".pkl")
        assert sha(p)==rec["weights"]
        # Only this invocation's newly created private models.
        with p.open("rb") as stream:
            fitted = pickle.load(stream)
        params = rec["params"]
        pred = ops.predict(fitted,prep.transform(x,f,params))*params["ys"]+params["ym"]
        assert pred.shape==f.shape and np.isfinite(pred).all()
        put(out/(name+".npy"),pred)
        files[name] = digest(pred)
    put(out/"predictions.json",dict(ids=digest(f),values=files,selection=sha(out/"selection.json")))

def score(folder,experiment,truth,f,seeds,q,record=True):
    out = folder/experiment
    receipt = load(out/"predictions.json")
    assert digest(f)==receipt["ids"] and sha(out/"selection.json")==receipt["selection"]
    sel = load(out/"selection.json")
    losses = {}
    for name in sel["models"]:
        p = np.load(out/(name+".npy"),allow_pickle=False)
        assert digest(p)==receipt["values"][name] and p.shape==truth.shape==f.shape
        job = load(out/(name+".json"))["job"]
        losses[job["model"],job["seed"]] = float(np.mean(abs(p-truth)))
    if record:
        put(out/"seed_losses.json",[dict(model=m,seed=s,native_mae=v) for (m,s),v in losses.items()])
    if sel["partial"]:
        return dict(partial=True,Ridge=losses["Ridge",0])
    assert len(losses)==sum(map(len,seeds.values()))
    return summarize(np.array([np.mean([losses[m,s] for s in seeds[m]]) for m in CLASSES]),sel["choices"],q)

def summarize(loss,choices,q):
    oracle = float(loss.min())
    stats = [numerical.evaluate(float(y),oracle,q) for y in loss]
    assert all(r["consistency_pass"] for r in stats)
    return dict(loss=loss.tolist(),oracle=oracle,denominator=max(oracle,1e-6*q),
                regret={k:float(stats[j]["stable_regret"]) for k,j in choices.items()})

def fixed_views(fid):
    records = {(r["model"],r["view"]):float(r["fixed_native_mae"]) for r in read(ROOT/"inputs/views.csv")
               if r["family"]==fid and r["experiment"]=="E1"}
    assert len(records)==15
    return np.array([[records[m,v] for v in "RCP"] for m in CLASSES])

def fixed_loss(fid):
    records = {(r["model"],int(r["seed"])):float(r["native_mae"]) for r in read(ROOT/"inputs/fixed.csv") if r["family"]==fid}
    assert len(records)==13
    return np.array([np.mean([records[m,s] for s in SEEDS[m]]) for m in CLASSES])

def route(w):
    return "fixed" if w==4 else "E2"

def plan():
    contracts = load(ROOT/"design/families.json")
    jobs = read(ROOT/"design/jobs.csv")
    exp = {}
    for c in contracts:
        f = c["family"]
        w = window(c["cadence_seconds"])
        assert w==c["W_E2"] and c["W_E1"]==4
        for v in VIEWS:
            for m in CLASSES:
                for s in SEEDS[m]:
                    for k in range(1,5):
                        for o in (80,100):
                            exp[f"E1_{f}_{v}_{m}_G{k}_O{o}_S{s}"] = ("fit",4)
                    exp[f"E1_{f}_{v}_{m}_REFIT_S{s}"] = ("fit",4)
                    exp[f"E2_{f}_{v}_{m}_S{s}"] = ("reuse" if w==4 else "fit",w)
    assert len(contracts)==24 and len(jobs)==len(exp)==12480
    assert {r["run_id"]:(r["action"],int(r["W"])) for r in jobs}==exp
    assert sum(v[0]=="reuse" for v in exp.values())==676
    print("Registered plan: E1 11232, E2 572, reuse 676")
    return contracts

def checks(h,z,c):
    fit,stop,score_ids = nested(z["P_train"],80)
    alt = h.copy()
    alt.loc[~alt.index.isin(prep.support(fit,4)),["mode","x"]] = ["outside",1e9]
    alt.loc[~alt.index.isin(fit),"y"] = -1e8
    p = prep.parameters(h,c,fit,4)
    assert p==prep.parameters(alt,c,fit,4)
    assert np.array_equal(prep.transform(h,fit,p),prep.transform(alt,fit,p))
    a = np.ones((5,3))
    a[0] += 1e-13
    assert choose(a)==dict(B2=1,B3=1,RCP=0,CP=0)
    a[0,0] = 1e5
    assert choose(a)["CP"]==0 and choose(a)["RCP"]==1
    assert route(window(600))=="fixed" and window(900)==3 and window(3600)==1
    assert (window(3600)-1)*3600==0 and np.array_equal(prep.support(fit,1),fit)
    assert prep.transform(h,fit,prep.parameters(h,c,fit,1)).shape[1]==1
    for partition in matched.PARTITIONS:
        older,recent = [matched.select(z["H"],z["F"],partition,arm)[0] for arm in matched.ARMS]
        assert len(older)==len(recent) and not np.intersect1d(prep.support(older,4),prep.support(recent,4)).size

def run(args):
    contracts = plan()
    if args.mode=="plan":
        return
    out = args.output
    out.mkdir(parents=True,exist_ok=False)
    demo = args.mode in ("quick","synthetic")
    quick = args.mode=="quick"
    study = args.mode=="study"
    if demo:
        synthetic(out)
        args.data_root = out
    if not study:
        c = load(args.data_root/"task.json")
        if not demo:
            c["family"]="CUSTOM"
        contracts = [c]
    seeds = {m:ss[:1] if demo else ss for m,ss in SEEDS.items()}
    registered_input = {}
    if study:
        identity=load(args.data_root/"identity.json")
        registered_input={r["family"]:r for r in identity}
        assert len(registered_input)==len(identity)==24
    waiting = []
    for c in contracts:
        fid = c["family"]
        folder = out/fid
        folder.mkdir()
        path = args.data_root/(fid+".csv" if study else "records.csv")
        if study:
            record=registered_input[fid]
            assert record["source"]==c["source_sha256"] and record["csv"]==sha(path)
        h,x,z = stage(path,c,folder)
        if demo:
            checks(h,z,c)
        names = ["E1"]
        if not quick:
            if study:
                put(folder/"fixed_selection.json",choose(fixed_views(fid)))
            else:
                names.append("fixed")
            if route(c["W_E2"])=="E2":
                names.append("E2")
        for name in names:
            build(folder,c,h,z,seeds,name,quick)
        for name in names:
            predict(folder,x,z["F"],name)
        with (folder/"indices.npz").open("xb") as stream:
            np.savez(stream,**z)
        waiting.append((c,folder,names,path))
        del x,h
    assert len(waiting)==len(contracts)
    put(out/"predictions_complete.json",[r[0]["family"] for r in waiting])
    from diagnostics import raw, errors
    for c,folder,names,path in waiting:
        contract=load(folder/"contract.json")
        assert sha(path)==contract["input_sha256"]
        with np.load(folder/"indices.npz",allow_pickle=False) as saved:
            z=dict(saved)
        assert all(digest(v.astype("<i8"))==contract["endpoints"][k] for k,v in z.items())
        y = np.load(folder/"truth.npy",allow_pickle=False)
        f = z["F"]
        assert load(folder/"truth_receipt.json")==dict(truth=digest(y),ids=digest(f))
        results = {e:score(folder,e,y,f,seeds,c["Q"]) for e in names}
        if demo:
            for e in names:
                other = score(folder,e,y+100,f,seeds,c["Q"],record=False)
                assert other!=results[e]
        if not quick:
            if study:
                a = fixed_views(c["family"])
                results["fixed"] = summarize(fixed_loss(c["family"]),load(folder/"fixed_selection.json"),c["Q"])
            else:
                a = np.array(load(folder/"fixed/selection.json")["views"])
            if route(c["W_E2"])=="fixed":
                results["E2"] = dict(reused=True,**results["fixed"])
            post = raw(c["family"],c,frame(path,c),z)
            post.update(errors(a,np.array(results["fixed"]["loss"]),c["Q"]))
            put(folder/"postscore.json",post)
        put(folder/"scores.json",results)
    if study:
        for e in ["E1","E2"]:
            for r in read(ROOT/("inputs/"+e+".csv")):
                fid=r["family"]
                proc=out/fid/e
                if not proc.exists():
                    assert e=="E2" and next(c["W_E2"] for c in contracts if c["family"]==fid)==4
                    assert r["reused"]=="True"
                    continue
                seed_record=[a for a in load(proc/"seed_losses.json")
                             if a["model"]==r["model"] and a["seed"]==int(r["seed"])]
                assert len(seed_record)==1
                np.testing.assert_allclose(seed_record[0]["native_mae"],float(r["native_mae"]),rtol=1e-12,atol=1e-14)
            for r in read(ROOT/("inputs/"+e+"_choices.csv")):
                f=out/r["family"]
                choices=load(f/e/"selection.json")["choices"] if (f/e).exists() else load(f/"fixed_selection.json")
                k="RCP" if r["rule"]=="PRR" else r["rule"]
                assert CLASSES[choices[k]]==r["model"]
                np.testing.assert_allclose(load(f/"scores.json")[e]["regret"][k],float(r["regret"]),rtol=1e-12,atol=1e-14)
    put(out/"done.json",dict(mode=args.mode,partial=quick,registered=study,families=len(waiting),seeds=seeds))
    print(args.mode,"complete",len(waiting))

if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode",required=True,choices=["plan","quick","synthetic","custom","study"])
    ap.add_argument("--output",type=Path)
    ap.add_argument("--data-root",type=Path)
    args = ap.parse_args()
    if args.mode!="plan" and not args.output:
        ap.error("choose a fresh --output")
    if args.mode in ("study","custom") and not args.data_root:
        ap.error("supply --data-root")
    run(args)

