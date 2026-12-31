"""Controlled history forks from common CE checkpoints."""
import argparse, copy, json
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from celnet_lr_counterfactual import load_config
from probe_1d import cache, sweep, isolated_rng, evaluate
from src.celnet.data import cifar_dataset
from src.celnet.models import get_model_class, initialize_model
from src.celnet.training import train_student_oracle
from src.celnet.utils import seed_everything

def optimizer(m,cfg,lr):
    return torch.optim.SGD(m.parameters(),lr=lr,momentum=cfg.momentum,weight_decay=cfg.weight_decay)

def history_epoch(m,opt,teacher,batches,device,kind,T):
    m.train()
    for x,y in batches:
        x,y=x.to(device),y.to(device)
        opt.zero_grad()
        z=m(x)
        ce=F.cross_entropy(z,y)
        if kind=="CE":
            loss=ce
        else:
            with torch.no_grad(): t=teacher(x)
            kl=T*T*F.kl_div(F.log_softmax(z/T,1),F.softmax(t/T,1),reduction="batchmean")
            hard=F.cross_entropy(z,t.argmax(1)) if kind=="KD" else ce
            loss=.9*kl+.1*hard
        loss.backward()
        opt.step()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/diversity_mwm_acc_220r.yaml")
    p.add_argument("--run_seed",type=int,required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--teacher_epochs",type=int,default=160)
    p.add_argument("--starts",type=int,nargs="+",default=[20,50])
    p.add_argument("--lengths",type=int,nargs="+",default=[1,5,20])
    p.add_argument("--history_lr",type=float,default=.05)
    for k in ["pairing_strategy","n_rounds","num_models","num_workers","batch_size","data_root"]:
        p.set_defaults(**{k:None})
    a=p.parse_args();cfg=load_config(a)
    seed_everything(a.run_seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train,val,_=cifar_dataset(batch_size=cfg.batch_size,seed=a.run_seed,num_workers=cfg.num_workers,root=cfg.data_root)
    n=len(val.dataset)
    _,diag=random_split(val.dataset,[n//2,n-n//2],generator=torch.Generator().manual_seed(a.run_seed+10000))
    ev=DataLoader(diag,batch_size=cfg.batch_size,shuffle=False,num_workers=0)
    def model(seed):
        return initialize_model(get_model_class(cfg.model),cfg.input_channels,cfg.pretrained,cfg.num_classes,seed=seed,device=device)
    teacher=model(a.run_seed+1000);opt=optimizer(teacher,cfg,.1)
    sch=torch.optim.lr_scheduler.MultiStepLR(opt,[max(1,int(a.teacher_epochs*.55)),max(2,int(a.teacher_epochs*.8))],gamma=.1)
    for e in range(a.teacher_epochs):
        train_student_oracle(teacher,train,opt,device,sch)
    teacher.eval()
    for p in teacher.parameters(): p.requires_grad_(False)
    teacher_acc,_=evaluate(teacher,ev,device)
    base=model(a.run_seed+2000);opt=optimizer(base,cfg,.1)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for epoch in range(1,max(a.starts)+1):
        train_student_oracle(base,train,opt,device)
        if epoch not in a.starts: continue
        with isolated_rng():
            start_acc,_=evaluate(copy.deepcopy(base),ev,device)
            forks={k:copy.deepcopy(base) for k in ("CE","KD","Mixed")}
            opts={k:optimizer(m,cfg,a.history_lr) for k,m in forks.items()}
            for h in range(1,max(a.lengths)+1):
                batches,evaluation=cache(train,ev,a.run_seed*100000+epoch*100+h)
                for k,m in forks.items():
                    with isolated_rng():
                        history_epoch(m,opts[k],teacher,batches,device,k,cfg.temperature)
                del batches,evaluation
                if h not in a.lengths: continue
                batches,evaluation=cache(train,ev,a.run_seed*100000+epoch*100+h+50000)
                for k,m in forks.items():
                    for row in sweep(m,opts[k],batches,evaluation,device):
                        rows.append(dict(row,seed=a.run_seed,start_epoch=epoch,history_epochs=h,history=k,
                            start_acc=start_acc,teacher_acc=teacher_acc,history_lr=a.history_lr))
                del batches,evaluation
                tmp=out/"probes.tmp";tmp.write_text(json.dumps(rows));tmp.replace(out/"probes.json")
                print("Completed",epoch,h,flush=True)
    print("Done",len(rows),flush=True)
if __name__=="__main__": main()
