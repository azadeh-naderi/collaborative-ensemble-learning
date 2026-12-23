"""Experiment 1B: isolated one-epoch objective interventions."""
import copy
import random
from contextlib import contextmanager
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from src.celnet.training import train_student_oracle, train_student_kd

@contextmanager
def isolated_rng():
    py, npstate, cpu = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        random.setstate(py)
        np.random.set_state(npstate)
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)

@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    n = correct = 0
    loss = 0.
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        z = model(x)
        n += y.numel()
        correct += (z.argmax(1) == y).sum().item()
        loss += F.cross_entropy(z, y, reduction="sum").item()
    return 100 * correct / n, loss / n

# (CE coefficient, LR multiplier, reset inherited momentum, decay multiplier)
CONTROLS = {
    "ce": (1.,1.,False,1.),
    "scaled_ce": (.1,1.,False,1.),
    "low_lr": (1.,.1,False,1.),
    "scaled_reset": (.1,1.,True,1.),
    "low_lr_reset": (1.,.1,True,1.),
    "ce_reset": (1.,1.,True,1.),
    "scaled_equivalent": (.1,1.,False,.1),
    "zero_ce": (0.,1.,False,1.),
}
KINDS = tuple(CONTROLS) + ("kd","none")

def norm(tensors):
    return torch.stack([t.detach().float().norm().square() for t in tensors]).sum().sqrt().item() if tensors else 0.

def branch(model,opt,teacher,batches,evaluation,device,kind,temperature,alpha):
    with isolated_rng():
        twin, optimizer = copy.deepcopy((model,opt))
        if not isinstance(optimizer,torch.optim.SGD):
            raise ValueError("SGD required")
        peer=copy.deepcopy(teacher).eval()
        params=list(twin.parameters())
        initial=[p.detach().clone() for p in params]
        beta,lr_mult,reset,decay_mult=CONTROLS.get(kind,(1.,1.,False,1.))
        for group in optimizer.param_groups:
            group["lr"] *= lr_mult
            group["weight_decay"] *= decay_mult
        for p in params:
            state=optimizer.state.get(p,{})
            if reset:
                state.pop("momentum_buffer",None)
            elif kind=="scaled_equivalent" and "momentum_buffer" in state:
                state["momentum_buffer"].mul_(.1)
        momentum_norm=norm([v["momentum_buffer"] for v in optimizer.state.values() if "momentum_buffer" in v])
        grad_sum=step_sum=0.
        steps=0
        if kind!="none":
            twin.train()
            for x,y in batches:
                x,y=x.to(device),y.to(device)
                optimizer.zero_grad()
                z=twin(x)
                if kind=="kd":
                    with torch.no_grad():
                        t=peer(x)
                    loss=(1-alpha)*F.cross_entropy(z,t.argmax(1))+alpha*temperature**2*F.kl_div(F.log_softmax(z/temperature,1),F.softmax(t/temperature,1),reduction="batchmean")
                else:
                    loss=beta*F.cross_entropy(z,y)
                loss.backward()
                grad_sum+=norm([p.grad for p in params if p.grad is not None])
                before=[p.detach().clone() for p in params]
                optimizer.step()
                step_sum+=norm([p.detach()-q for p,q in zip(params,before)])
                steps+=1
        acc,loss=evaluate(twin,evaluation,device)
        return acc,loss,dict(gradient_norm=grad_sum/max(steps,1),step_norm=step_sum/max(steps,1),displacement=norm([p.detach()-q for p,q in zip(params,initial)]),momentum_norm=momentum_norm)

def probe_all(models, registry, cfg, train_loader, eval_loader, start, pairs, history, device, round_id):
    rows = []
    with isolated_rng():
        # Dedicated loaders: never advance the baseline loader or its workers.
        seed = cfg.run_seed * 100000 + round_id
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        batches = list(DataLoader(train_loader.dataset, batch_size=train_loader.batch_size,
                       shuffle=True, num_workers=0, drop_last=train_loader.drop_last,
                       generator=torch.Generator().manual_seed(seed)))
        evaluation = list(DataLoader(eval_loader.dataset, batch_size=eval_loader.batch_size,
                          shuffle=False, num_workers=0))
        peers = {i:m for m,i in models if i != 0}
        oracle_partner = next(b if a == 0 else a for (_,a),(_,b) in pairs if 0 in (a,b))
        ranks = sorted(peers, key=lambda i:(start[i][0],i))
        for i, model in peers.items():
            j = max((k for k in peers if k != i), key=lambda k:(start[k][0],k))
            # Registry.get may initialize an optimizer. Use a temporary registry
            # for learners that have not yet trained.
            from src.celnet.training import OptimizerRegistry
            reg = registry if i in registry._optimizers else OptimizerRegistry()
            opt, _ = reg.get(i, model, cfg.optimizer_type, cfg.learning_rate, cfg.momentum,
                             cfg.weight_decay, cfg.use_scheduler, cfg.n_rounds, cfg.gamma)
            pre, pre_loss = evaluate(copy.deepcopy(model), evaluation, device)
            row = dict(policy=cfg.pairing_strategy, seed=cfg.run_seed, round=round_id,
                       learner=i, teacher=j, rank=ranks.index(i)+1, oracle_selected=i==oracle_partner,
                       pre_acc=pre, pre_loss=pre_loss, pairing_acc=start[i][0],
                       teacher_gap=start[j][0]-start[i][0], lr=opt.param_groups[0]["lr"],
                       ce_updates=history[i][0], kd_updates=history[i][1],
                       kd_since_ce=history[i][2], teacher_ce_updates=history[j][0],
                       teacher_kd_updates=history[j][1])
            for kind in KINDS:
                acc, loss, metrics = branch(model,opt,peers[j],batches,evaluation,device,kind,cfg.temperature,cfg.alpha)
                row.update({kind+"_"+k:v for k,v in metrics.items()})
                row[kind+"_gain"] = acc-pre
                row[kind+"_loss_change"] = loss-pre_loss
            row["ce_minus_kd"] = row["ce_gain"]-row["kd_gain"]
            rows.append(row)
            print("Probe", round_id, i, "CE", row["ce_gain"], "KD", row["kd_gain"], flush=True)
    return rows
