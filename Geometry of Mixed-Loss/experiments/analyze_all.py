import argparse
import json
from pathlib import Path
import pandas as pd

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",default="Geometry of Mixed-Loss/results/all_learner_counterfactual")
    a=p.parse_args()
    root=Path(a.root)
    rows=[r for f in root.glob("*/seed*/probes.json") for r in json.loads(f.read_text())]
    if not rows:
        raise SystemExit("No probe results found")
    d=pd.DataFrame(rows).drop_duplicates(["policy","seed","round","learner"])
    d["ce_harm_kd_help"]=(d.ce_gain<0)&(d.kd_gain>0)
    d["mixed_minus_scaled"]=d.mixed_gain-d.scaled_ce_gain
    d["accuracy_bin"]=pd.cut(d.pre_acc,range(0,105,5),include_lowest=True)
    cols=["ce_gain","kd_gain","mixed_gain","scaled_ce_gain","ce_minus_kd","mixed_minus_scaled","ce_harm_kd_help"]
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    d.to_csv(out/"probes.csv",index=False)
    for name,keys in [("seed",["policy","seed"]),("round",["policy","round","seed"]),("accuracy",["policy","accuracy_bin","seed"]),("selection",["policy","oracle_selected","seed"]),("history",["policy","kd_since_ce","seed"])]:
        table=d.groupby(keys,observed=True)[cols].mean()
        table["n"]=d.groupby(keys,observed=True).size()
        table.to_csv(out/(name+".csv"))
        if name=="seed": print(table.to_string())
if __name__=="__main__":
    main()
