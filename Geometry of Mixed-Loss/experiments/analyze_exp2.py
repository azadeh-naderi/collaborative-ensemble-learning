import json
from pathlib import Path
import pandas as pd
root=Path("Geometry of Mixed-Loss/results/controlled_history_exp2")
rows=[r for f in root.glob("seed*/probes.json") for r in json.loads(f.read_text())]
if not rows: raise SystemExit("No results")
d=pd.DataFrame(rows)
keys=["seed","start_epoch","history_epochs","history","probe_lr"]
if d.duplicated(keys).any(): raise ValueError("Duplicate probes")
out=root/"analysis";out.mkdir(exist_ok=True)
d.to_csv(out/"probes.csv",index=False)
print(d.groupby("seed").size())
p=d.pivot(index=["seed","start_epoch","history_epochs","probe_lr"],columns="history",values="gain")
p["KD_minus_CE"]=p.KD-p.CE
p["Mixed_minus_CE"]=p.Mixed-p.CE
p.to_csv(out/"paired.csv")
s=d.groupby(["history","history_epochs","probe_lr"])[["gain","pre_acc","loss_change","displacement"]].mean()
s.to_csv(out/"summary.csv")
print(s.round(4).to_string())
