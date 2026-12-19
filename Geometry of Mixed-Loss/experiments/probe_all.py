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

def branch(model, opt, teacher, batches, evaluation, device, kind, temperature, alpha):
    with isolated_rng():
        twin, optimizer = copy.deepcopy((model, opt))
        peer = copy.deepcopy(teacher).eval()
        if kind == "ce":
            train_student_oracle(twin, batches, optimizer, device)
        elif kind == "kd":
            train_student_kd(twin, peer, batches, optimizer, device, temperature, alpha)
        elif kind in ("mixed", "scaled_ce"):
            twin.train()
            for x, y in batches:
                x, y = x.to(device), y.to(device)
                z = twin(x)
                loss = (1-alpha)*F.cross_entropy(z, y)
                if kind == "mixed":
                    with torch.no_grad():
                        t = peer(x)
                    loss = loss + alpha*temperature**2*F.kl_div(
                        F.log_softmax(z/temperature, dim=1),
                        F.softmax(t/temperature, dim=1), reduction="batchmean")
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        elif kind != "none":
            raise ValueError(kind)
        return evaluate(twin, evaluation, device)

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
            for kind in ("ce","kd","mixed","scaled_ce","none"):
                acc, loss = branch(model,opt,peers[j],batches,evaluation,device,kind,cfg.temperature,cfg.alpha)
                row[kind+"_gain"] = acc-pre
                row[kind+"_loss_change"] = loss-pre_loss
            row["ce_minus_kd"] = row["ce_gain"]-row["kd_gain"]
            rows.append(row)
            print("Probe", round_id, i, "CE", row["ce_gain"], "KD", row["kd_gain"], flush=True)
    return rows
