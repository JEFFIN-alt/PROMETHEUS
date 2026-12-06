"""Frozen Experiment A panel and decision rules."""
from itertools import combinations
import random
from statistics import correlation, mean, median


MODELS = (("linear", ()), ("cnn8", (8,)), ("cnn8x16", (8,16)), ("cnn16x32", (16,32)))
PANEL = {f"{name}-{rate}": (channels, rate) for name, channels in MODELS for rate in (0.0005, 0.002)}
PROXIES = (("full",1), ("full",2), ("quarter",1), ("quarter",2), ("quarter",4))


def schedule():
    jobs = []
    for seed in (17,29,43):
        block = [(seed, pool, key, 4) for pool in ("full","quarter") for key in PANEL]
        random.Random(7000+seed).shuffle(block)
        if seed == 17:
            pilots = [(17,"full",key,4) for key in ("linear-0.0005","cnn16x32-0.0005")]
            block = pilots + [job for job in block if job not in pilots]
        jobs.extend(block)
    return jobs


def compare(a, b, panel_size=8):
    if a.keys() != b.keys() or len(a) != panel_size:
        raise ValueError("Incomplete candidate panel")
    keys = sorted(a)
    def ranks(values):
        return [1 + sum(v > values[k] for v in values.values())
                + (sum(v == values[k] for v in values.values())-1)/2 for k in keys]
    def top(values):
        order = sorted(keys, key=lambda k: (-values[k], k))
        tied = [k for k in order if values[k]==values[order[1]]] if values[order[1]]==values[order[2]] else []
        return order[:2], tied
    x, y = ranks(a), ranks(b)
    at, ab = top(a)
    bt, bb = top(b)
    return {"rho": correlation(x,y) if len(set(x))>1 and len(set(y))>1 else None,
            "retention": len(set(at)&set(bt))/2, "top_two":[at,bt], "boundary_ties":[ab,bb],
            "ranks":dict(zip(keys,zip(x,y)))}


def panel(rows, seed, pool, epoch):
    return {r["candidate"]:r["scores"][epoch-1] for r in rows if r["seed"]==seed and r["pool"]==pool}


def passes(result, threshold):
    return result["rho"] is not None and result["rho"] >= threshold and result["retention"] >= 0.5


def nominate(rows):
    eligible = []
    comparisons = {}
    for pool, epoch in PROXIES:
        checks = [compare(panel(rows,s,pool,epoch),panel(rows,s,"full",4)) for s in (17,29)]
        comparisons[f"{pool}-{epoch}"] = checks
        if all(passes(c,0.8) for c in checks):
            cost = mean(r["elapsed"] - sum(r["epoch_seconds"][epoch:]) for r in rows
                        if r["pool"]==pool and r["seed"] in (17,29))
            eligible.append((cost,pool,epoch))
    return {"proxy":list(min(eligible)[1:]) if eligible else None, "comparisons":comparisons}


def evaluate(rows, nomination, confirmations):
    seeds = (17,29,43)
    stability = [compare(panel(rows,a,"full",4),panel(rows,b,"full",4)) for a,b in combinations(seeds,2)]
    result = {"seed_stability":stability, "single_seed":all(passes(c,0.7) for c in stability),
              "accepted_proxy":None, "nomination":nomination}
    timings = {}
    for pool in ("full","quarter"):
        for candidate in PANEL:
            matches = [r for r in rows if r["candidate"]==candidate and r["pool"]==pool]
            if sorted(r["seed"] for r in matches)!=list(seeds):
                raise ValueError("Incomplete or duplicated reference trajectory")
            group = {}
            for label, values in (("candidate_seconds",[r["elapsed"] for r in matches]),
                                  ("epoch_seconds",[s for r in matches for s in r["epoch_seconds"]])):
                group[label] = {"median":median(values),"min":min(values),"max":max(values)}
            timings[f"{candidate}/{pool}"] = group
    result["timings"] = timings
    result["holdout_comparisons"] = {f"{p}-{e}":compare(panel(rows,43,p,e),panel(rows,43,"full",4))
                                     for p,e in PROXIES}
    if nomination["proxy"]:
        pool, epoch = nomination["proxy"]
        expected = {"linear-0.0005","cnn8-0.0005","cnn16x32-0.0005"}
        if len(confirmations)!=3 or {r["candidate"] for r in confirmations} != expected:
            raise ValueError("Incomplete standalone timings")
        refs = [r for r in rows if r["seed"]==43 and r["pool"]=="full" and r["candidate"] in expected]
        speed = sum(r["elapsed"] for r in refs)/sum(r["elapsed"] for r in confirmations)
        scores = panel(rows,43,pool,epoch)
        agreement = all(abs(round(6000*r["scores"][-1])-round(6000*scores[r["candidate"]]))<=1
                        for r in confirmations)
        result.update(speedup=speed, prefix_agreement=agreement)
        # Retain startup, final readback and latency costs in each prefix estimate.
        # Correct the mixed-panel projection by the measured standalone/prefix ratio.
        proxy_rows = [r for r in rows if r["pool"]==pool and r["seed"]==43]
        prefix = {r["candidate"]:r["elapsed"]-sum(r["epoch_seconds"][epoch:]) for r in proxy_rows}
        if min(prefix.values())<=0:
            raise ValueError("Inconsistent prefix timing")
        adjustment = sum(r["elapsed"] for r in confirmations)/sum(prefix[k] for k in expected)
        result["projected_proxy_candidates_per_hour"] = 3600/(mean(prefix.values())*adjustment)
        if (result["single_seed"] and passes(result["holdout_comparisons"][f"{pool}-{epoch}"],0.8)
                and speed>=1.5 and agreement):
            result["accepted_proxy"] = [pool,epoch]
    return result
