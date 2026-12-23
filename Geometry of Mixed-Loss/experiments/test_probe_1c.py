import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import copy
import torch
from torch import nn
from probe_1c import branch,KINDS
m=nn.Sequential(nn.Linear(4,8),nn.BatchNorm1d(8),nn.Linear(8,3))
t=copy.deepcopy(m)
opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9,weight_decay=.0001)
b=[(torch.randn(8,4),torch.randint(0,3,(8,))) for _ in range(3)]
nn.functional.cross_entropy(m(b[0][0]),b[0][1]).backward()
opt.step()
before=copy.deepcopy(m.state_dict())
teacher=copy.deepcopy(t.state_dict())
state=copy.deepcopy(opt.state_dict())
rng=torch.get_rng_state().clone()
results={}
for k in KINDS:
    results[k]=branch(m,opt,t,b,b,"cpu",k,4.,.9)
    assert all(torch.equal(v,m.state_dict()[n]) for n,v in before.items())
    assert all(torch.equal(v,t.state_dict()[n]) for n,v in teacher.items())
    assert torch.equal(rng,torch.get_rng_state())
    assert opt.state_dict()["param_groups"]==state["param_groups"]
    for n,v in state["state"].items():
        assert torch.equal(v["momentum_buffer"],opt.state_dict()["state"][n]["momentum_buffer"])
a,c=results["low_lr"],results["scaled_equivalent"]
assert abs(a[1]-c[1])<1e-5
assert abs(a[2]["displacement"]-c[2]["displacement"])<1e-5
print("Experiment 1C isolation and SGD equivalence tests passed")
