"""Independent conventional CE control, same data split and optimizer."""
import argparse
from pathlib import Path
import torch
from torch.utils.data import DataLoader,random_split
from celnet_lr_counterfactual import load_config, REPO
from probe_1d import cache,sweep,isolated_rng
from src.celnet.data import cifar_dataset
from src.celnet.models import get_model_class,initialize_model
from src.celnet.training import OptimizerRegistry,train_student_oracle
from src.celnet.utils import seed_everything,save_json

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",default="configs/diversity_mwm_acc_220r.yaml")
    p.add_argument("--run_seed",type=int,required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--probe_epochs",nargs="+",type=int,default=[5,10,15,20,30,40,50,75,100,120,150,180,220])
    p.add_argument("--n_rounds",type=int,default=None)
    for k in ["pairing_strategy","num_models","num_workers","batch_size","data_root"]:
        p.set_defaults(**{k:None})
    a=p.parse_args()
    cfg=load_config(a)
    seed_everything(cfg.run_seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train,val,_=cifar_dataset(batch_size=cfg.batch_size,seed=cfg.run_seed,num_workers=cfg.num_workers,root=cfg.data_root)
    n=len(val.dataset)
    _,diag=random_split(val.dataset,[n//2,n-n//2],generator=torch.Generator().manual_seed(cfg.run_seed+10000))
    evaluation=DataLoader(diag,batch_size=cfg.batch_size,shuffle=False,num_workers=0)
    model=initialize_model(get_model_class(cfg.model),cfg.input_channels,cfg.pretrained,cfg.num_classes,seed=cfg.model_seeds[1],device=device)
    opt,sch=OptimizerRegistry().get(1,model,cfg.optimizer_type,cfg.learning_rate,cfg.momentum,cfg.weight_decay,cfg.use_scheduler,cfg.n_rounds,cfg.gamma)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for epoch in range(1,cfg.n_rounds+1):
        if epoch in a.probe_epochs:
            with isolated_rng():
                batches,ev=cache(train,evaluation,cfg.run_seed*100000+epoch)
                for row in sweep(model,opt,batches,ev,device):
                    rows.append(dict(row,policy="CE_only",seed=cfg.run_seed,round=epoch,learner=1,
                        history_lr=opt.param_groups[0]["lr"],ce_updates=epoch-1,kd_updates=0))
                save_json(rows,out/"probes.json")
                del batches,ev
        train_student_oracle(model,train,opt,device,sch)
        print("Epoch",epoch,flush=True)
if __name__=="__main__": main()
