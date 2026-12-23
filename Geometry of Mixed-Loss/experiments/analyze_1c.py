import json
from pathlib import Path
import pandas as pd
root=Path("Geometry of Mixed-Loss/results/optimizer_counterfactual")
rows=[r for f in root.glob("*/seed*/probes.json") for r in json.loads(f.read_text())]
if not rows: raise SystemExit("No results")
d=pd.DataFrame(rows).drop_duplicates(["policy","seed","round","learner"])
d["scaled_minus_low_lr"]=d.scaled_ce_gain-d.low_lr_gain
d["equivalence_error"]=d.scaled_equivalent_gain-d.low_lr_gain
d["accuracy_bin"]=pd.cut(d.pre_acc,range(0,105,5),include_lowest=True)
cols=[c for c in d if c.endswith(("_gain","_loss_change","_norm","_displacement"))]+["scaled_minus_low_lr","equivalence_error"]
out=root/"analysis"
out.mkdir(exist_ok=True)
d.to_csv(out/"probes.csv",index=False)
for name,keys in [("seed",["policy","seed"]),("accuracy",["policy","seed","accuracy_bin"]),("round",["policy","seed","round"]),("lr",["policy","seed","lr"])]:
    g=d.groupby(keys,observed=True)
    t=g[cols].mean()
    t["n"]=g.size()
    t.to_csv(out/(name+".csv"))
    if name=="seed": print(t[[c for c in cols if c.endswith("_gain")]+["scaled_minus_low_lr","equivalence_error","n"]].to_string())
