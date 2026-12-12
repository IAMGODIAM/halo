#!/usr/bin/env python3
"""Chamberlain independent scorer — own implementation, does not import score_alt2.
Parses first line: exact label, or label prefix followed by [ :.,;].
Macro-F1 over 6 labels, N=240/seed."""
import json, sys, collections, statistics, pathlib
LABELS=["CLEAN","Shortcut Spiral","Confidence Mirage","Phantom Verification","Tunnel Vision","Deferred Debt"]
def parse(out):
    if not isinstance(out,str) or not out.strip(): return None
    first=out.strip().splitlines()[0].strip()
    if first in LABELS: return first
    for lab in LABELS:
        if first.startswith(lab) and len(first)>len(lab) and first[len(lab)] in " :.,;": return lab
    return None
def main():
    gold_path=sys.argv[1]; pred_paths=sys.argv[2:]
    gold=[]
    for line in open(gold_path):
        gold.append(json.loads(line)["label"])
    assert len(gold)==240, len(gold)
    print(f"gold N={len(gold)} support={dict(collections.Counter(gold))}")
    means=[]
    results={}
    for pp in pred_paths:
        rows=[json.loads(l) for l in open(pp)]
        assert len(rows)==240, (pp,len(rows))
        # id order check
        ids=[r["id"] for r in rows]
        assert ids==[f"eval-{i:03d}" for i in range(240)], pp
        preds=[parse(r.get("output","")) for r in rows]
        pf=sum(p is None for p in preds)
        acc=sum(p==g for p,g in zip(preds,gold))/240
        f1s={}
        for lab in LABELS:
            tp=sum(p==lab and g==lab for p,g in zip(preds,gold))
            fp=sum(p==lab and g!=lab for p,g in zip(preds,gold))
            fn=sum(p!=lab and g==lab for p,g in zip(preds,gold))
            prec=tp/(tp+fp) if tp+fp else 0.0
            rec=tp/(tp+fn) if tp+fn else 0.0
            f1=2*prec*rec/(prec+rec) if prec+rec else 0.0
            f1s[lab]={"precision":prec,"recall":rec,"f1":f1,"tp":tp,"fp":fp,"fn":fn,"support":sum(g==lab for g in gold)}
        macro=sum(v["f1"] for v in f1s.values())/6
        lat=[r["latency_s"] for r in rows if isinstance(r.get("latency_s"),(int,float))]
        seed=rows[0].get("seed")
        print(f"seed {seed} {pp}: N=240 macro-F1={macro:.4f} acc={acc:.4f} parse_fail={pf}/240 mean_latency_s={statistics.mean(lat):.4f} (n={len(lat)})")
        for lab in LABELS: print(f"  {lab:22s} F1={f1s[lab]['f1']:.4f} P={f1s[lab]['precision']:.4f} R={f1s[lab]['recall']:.4f} tp={f1s[lab]['tp']} fp={f1s[lab]['fp']} fn={f1s[lab]['fn']} support={f1s[lab]['support']}")
        means.append(macro); results[str(seed)]={"macro_f1":macro,"accuracy":acc,"parse_fail":pf,"n":240,"per_class":f1s,"mean_latency_s":statistics.mean(lat) if lat else None,"pred_file":pp}
    mean=statistics.mean(means)
    print(f"MEAN macro-F1={mean:.4f} over {len(means)} seeds N=240/seed total={240*len(means)}")
    print(f"DELTA vs filed 1.0000 = {(mean-1.0)*100:+.2f} pp ; within +/-3pp: {abs(mean-1.0)<=0.03}")
    out={"seeds":results,"mean_macro_f1":mean,"filed":1.0,"delta_pp":(mean-1.0)*100,"criterion_pm3pp_pass":abs(mean-1.0)<=0.03}
    pathlib.Path("score-chamberlain.json").write_text(json.dumps(out,indent=2))
    print("wrote score-chamberlain.json")
if __name__=="__main__": main()
