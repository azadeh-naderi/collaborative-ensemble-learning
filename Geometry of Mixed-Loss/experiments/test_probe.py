import copy
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from torch import nn
from probe_all import branch

def test():
    m=nn.Sequential(nn.Linear(4,8),nn.BatchNorm1d(8),nn.Linear(8,3))
    t=copy.deepcopy(m)
    opt=torch.optim.SGD(m.parameters(),lr=.1,momentum=.9)
    batches=[(torch.randn(8,4),torch.randint(0,3,(8,)))]
    x,y=batches[0]
    nn.functional.cross_entropy(m(x),y).backward()
    opt.step()
    before=copy.deepcopy(m.state_dict())
    teacher=copy.deepcopy(t.state_dict())
    state=copy.deepcopy(opt.state_dict())
    rng=torch.get_rng_state().clone()
    for kind in ("ce","kd","mixed","scaled_ce","none"):
        branch(m,opt,t,batches,batches,"cpu",kind,4.,.9)
        assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
        assert all(torch.equal(v,t.state_dict()[k]) for k,v in teacher.items())
        assert torch.equal(rng,torch.get_rng_state())
        for k,v in state["state"].items():
            assert torch.equal(v["momentum_buffer"],opt.state_dict()["state"][k]["momentum_buffer"])
    print("Branch isolation test passed")
if __name__=="__main__":
    test()
