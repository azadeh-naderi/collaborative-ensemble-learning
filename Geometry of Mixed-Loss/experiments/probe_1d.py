"""Absolute LR sweep with reset momentum for matched interventions."""
import copy
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from probe_1c import isolated_rng, evaluate, norm
from src.celnet.training import train_student_oracle, OptimizerRegistry

RATES=(.001,.0025,.005,.01,.02,.05,.1,.2)

def sweep(model,opt,batches,evaluation,device):
    pre,pre_loss=evaluate(copy.deepcopy(model),evaluation,device)
    rows=[]
    for lr in RATES:
        with isolated_rng():
            twin,optimizer=copy.deepcopy((model,opt))
            for group in optimizer.param_groups:
                group["lr"]=lr
            for state in optimizer.state.values():
                state.pop("momentum_buffer",None)
            initial=[p.detach().clone() for p in twin.parameters()]
            train_student_oracle(twin,batches,optimizer,device)
            acc,loss=evaluate(twin,evaluation,device)
            rows.append(dict(probe_lr=lr,gain=acc-pre,loss_change=loss-pre_loss,
                pre_acc=pre,pre_loss=pre_loss,displacement=norm([p.detach()-q for p,q in zip(twin.parameters(),initial)])))
    return rows

def cache(train_loader,eval_loader,seed):
    random.seed(seed)
    np.random.seed(seed%2**32)
    torch.manual_seed(seed)
    batches=list(DataLoader(train_loader.dataset,batch_size=train_loader.batch_size,shuffle=True,
        num_workers=0,drop_last=train_loader.drop_last,generator=torch.Generator().manual_seed(seed)))
    evaluation=list(DataLoader(eval_loader.dataset,batch_size=eval_loader.batch_size,shuffle=False,num_workers=0))
    return batches,evaluation

def probe_all(models,registry,cfg,train_loader,eval_loader,start,pairs,history,device,round_id):
    rows=[]
    with isolated_rng():
        batches,evaluation=cache(train_loader,eval_loader,cfg.run_seed*100000+round_id)
        for model,i in models:
            if i==0: continue
            reg=registry if i in registry._optimizers else OptimizerRegistry()
            opt,_=reg.get(i,model,cfg.optimizer_type,cfg.learning_rate,cfg.momentum,cfg.weight_decay,
                cfg.use_scheduler,cfg.n_rounds,cfg.gamma)
            for row in sweep(model,opt,batches,evaluation,device):
                rows.append(dict(row,policy=cfg.pairing_strategy,seed=cfg.run_seed,round=round_id,
                    learner=i,history_lr=opt.param_groups[0]["lr"],ce_updates=history[i][0],kd_updates=history[i][1]))
    return rows
