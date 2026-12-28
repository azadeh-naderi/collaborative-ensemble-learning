import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import copy
import torch
from torch import nn
from probe_1d import sweep,RATES
m=nn.Sequential(nn.Linear(4,8),nn.BatchNorm1d(8),nn.Linear(8,3))
opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,weight_decay=.0001)
b=[(torch.randn(8,4),torch.randint(0,3,(8,)))]
nn.functional.cross_entropy(m(b[0][0]),b[0][1]).backward();opt.step()
before=copy.deepcopy(m.state_dict());state=copy.deepcopy(opt.state_dict())
rng=torch.get_rng_state().clone()
rows=sweep(m,opt,b,b,"cpu")
assert [r["probe_lr"] for r in rows]==list(RATES)
assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
assert opt.state_dict()["param_groups"]==state["param_groups"]
for k,v in state["state"].items():
    assert torch.equal(v["momentum_buffer"],opt.state_dict()["state"][k]["momentum_buffer"])
assert torch.equal(rng,torch.get_rng_state())
print("Experiment 1D isolation test passed")
