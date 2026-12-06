"""Finite FP32 EMA checkpoints, exact validation-AP selection, no silent recovery."""
import argparse
from copy import deepcopy
import hashlib
import math
from pathlib import Path
import sys
import traceback
from common import ROOT, allocation, best_epoch, config, dataset_copy, now, read, sha, write


def state_hash(model):
    import torch
    h=hashlib.sha256()
    for k,v in sorted(model.state_dict().items()):
        x=v.detach().cpu().contiguous()
        h.update(k.encode()); h.update(str((x.dtype,tuple(x.shape))).encode()); h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def run(model_name,smoke):
    hardware=allocation(gpu=True)
    import torch
    import ultralytics
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.nn.tasks import load_checkpoint
    from ultralytics.utils.torch_utils import unwrap_model
    cfg=config(); recipe=dict(cfg['train'])
    if not smoke:
        for name in cfg['weights']:
            receipt=read(ROOT/'training'/('smoke-'+name)/'receipt.json')
            if receipt['status']!='passed' or not receipt['smoke']: raise ValueError('Both smoke runs must pass first')
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1: raise ValueError('Need exactly one visible GPU')
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    tag=('smoke-' if smoke else '')+model_name
    result=ROOT/'training'/tag
    result.mkdir(parents=True,exist_ok=False)
    yaml,counts=dataset_copy(tag,smoke)
    if smoke: recipe.update(epochs=2,imgsz=640,batch=2,nbs=2,workers=2,close_mosaic=0)
    recipe.update(model=cfg['weights'][model_name],data=str(yaml),project=str(result),name='run',exist_ok=False,device='0')
    source,_=load_checkpoint(cfg['weights'][model_name]); source=source.float()
    source_state={k:v.detach().cpu().clone() for k,v in source.state_dict().items()}; del source

    class AuditedTrainer(DetectionTrainer):
        def _setup_train(self):
            super()._setup_train()
            self.records=[]; self.selected=None; self.steps_checked=0
            model=unwrap_model(self.model)
            if model.model[-1].nc!=1: raise ValueError('Wrong class count')
            head=f'model.{len(model.model)-1}.'; transferred=[]; reinitialised=[]
            for k,v in model.state_dict().items():
                ref=source_state.get(k)
                if ref is not None and ref.shape==v.shape:
                    if not torch.equal(ref.to(v.dtype),v.detach().cpu()): raise ValueError(f'Transfer differs: {k}')
                    transferred.append(k)
                else:
                    if not k.startswith(head): raise ValueError(f'Reinitialised outside head: {k}')
                    reinitialised.append(k)
            if not transferred or not reinitialised: raise ValueError('Invalid transfer pattern')
            for k,expected in recipe.items():
                if k in ('model','data','project','name','exist_ok','device'): continue
                actual=getattr(self.args,k)
                if actual!=expected: raise ValueError(f'Effective argument differs {k}: {actual} != {expected}')
            if type(self.optimizer).__name__!='SGD' or self.accumulate!=1: raise ValueError('Optimizer/accumulation differs')
            if len(self.train_loader.dataset)!=counts['train_all'] or len(self.test_loader.dataset)!=counts['val']: raise ValueError('Dataset length differs')
            self.initial_hash=state_hash(model)
            write(result/'setup.json',{'status':'passed','hardware':hardware,'effective_args':vars(self.args),'transfer':{'transferred':len(transferred),'reinitialised':reinitialised},'initial_state_sha256':self.initial_hash,'counts':counts,'ultralytics':ultralytics.__version__})

        def optimizer_step(self):
            if self.batch_size!=recipe['batch'] or self.accumulate!=1: raise ValueError('Batch changed, possibly automatic OOM recovery')
            grads=[p.grad for p in self.model.parameters() if p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads) or not any(torch.count_nonzero(g).item() for g in grads):
                raise ValueError('Missing, zero or nonfinite gradients')
            self.steps_checked+=1
            super().optimizer_step()

        def _handle_nan_recovery(self,epoch):
            if self.loss is not None and not torch.isfinite(self.loss).all(): raise ValueError('Nonfinite training loss; no automatic recovery')
            return False

        def save_model(self):
            score=float(self.metrics['metrics/mAP50-95(B)']); epoch=int(self.epoch)+1
            if not math.isfinite(score): raise ValueError('Nonfinite validation AP')
            ema=deepcopy(self.ema.ema).float().cpu().eval()
            if hasattr(ema,'criterion'): ema.criterion=None
            if not all(torch.isfinite(v).all().item() for v in ema.state_dict().values()): raise ValueError('Nonfinite EMA; no sanitisation')
            digest=state_hash(ema)
            if digest==self.initial_hash: raise ValueError('Model did not change')
            record={'epoch':epoch,'val_AP':score,'metrics':dict(self.metrics),'state_sha256':digest,'steps_checked':self.steps_checked}
            path=result/f'epoch-{epoch:02d}.pt'
            if path.exists(): raise ValueError('Duplicate epoch checkpoint')
            torch.save({'model':ema,'ema':None,'optimizer':None,'epoch':epoch-1,'train_args':vars(self.args),
                        'train_metrics':dict(self.metrics),'version':ultralytics.__version__,'date':now(),
                        'grape_deploy':{'epoch_one_based':epoch,'val_AP':score,'state_sha256':digest}},path)
            check,raw=load_checkpoint(path)
            if raw['epoch']!=epoch-1 or state_hash(check.float())!=digest: raise ValueError('Checkpoint reload identity failed')
            record.update(checkpoint=str(path),checkpoint_sha256=sha(path))
            self.records.append(record)
            chosen=best_epoch(self.records)
            self.selected=chosen
            self.best=Path(chosen['checkpoint']); self.last=path
            write(result/'epochs.json',self.records)
            write(result/'selected.json',dict(chosen,selection='maximum val AP; exact ties use earliest epoch',split='original val',status='provisional'))
            return True

        def final_eval(self):
            # Do not strip, recast, overwrite metadata, or add another validation row.
            if len(self.records)!=recipe['epochs']: raise ValueError('Training ended before the declared cap')
            chosen=best_epoch(self.records)
            if chosen!=self.selected: raise ValueError('Selection mismatch')
            write(result/'selected.json',dict(chosen,selection='maximum val AP; exact ties use earliest epoch',split='original val',status='passed'))

    trainer=AuditedTrainer(overrides=recipe)
    try:
        trainer.train()
        selected=read(result/'selected.json')
        if selected['status']!='passed': raise ValueError('No passed selected checkpoint')
        write(result/'receipt.json',{'status':'passed','model':model_name,'smoke':smoke,'epochs':recipe['epochs'],'selected':selected,'last':trainer.records[-1],'source_sha256':sha(cfg['weights'][model_name]),'hardware':hardware,'finished_at':now()})
    except Exception as exc:
        write(result/'failure.json',{'status':'failed','error':str(exc),'traceback':traceback.format_exc(),'at':now()})
        raise


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--model',required=True,choices=['yolo26n','yolo26s']); p.add_argument('--smoke',action='store_true')
    a=p.parse_args(); run(a.model,a.smoke)
