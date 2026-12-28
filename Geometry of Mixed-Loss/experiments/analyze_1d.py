import json
from pathlib import Path
import pandas as pd
root=Path("Geometry of Mixed-Loss/results/lr_history_counterfactual")
rows=[r for f in root.glob("*/seed*/probes.json") for r in json.loads(f.read_text())]
if not rows: raise SystemExit("No results")
d=pd.DataFrame(rows).drop_duplicates(["policy","seed","round","learner","probe_lr"])
d["accuracy_bin"]=pd.cut(d.pre_acc,range(0,105,5),include_lowest=True)
d["updates"]=d.ce_updates+d.kd_updates
d["update_bin"]=pd.cut(d.updates,[-1,19,39,59,79,99,119,159,220])
out=root/"analysis";out.mkdir(exist_ok=True)
d.to_csv(out/"probes.csv",index=False)
for name,keys in [("seed",["policy","seed","probe_lr"]),("accuracy",["policy","seed","accuracy_bin","probe_lr"]),("matched",["policy","seed","accuracy_bin","update_bin","history_lr","probe_lr"])]:
    g=d.groupby(keys,observed=True)
    t=g[["gain","loss_change","displacement"]].mean()
    t["n"]=g.size()
    t.to_csv(out/(name+".csv"))
    if name=="seed": print(t.to_string())
