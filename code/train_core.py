"""Portable new-run recipe; not a recovered historical training trajectory."""
import _bootstrap
import argparse,csv,json,random,time
from pathlib import Path
import numpy as np
from xuanwu.io import read_rows,write_json,write_rows,sha256

def split(rows,fold):
    values={r['fold'] for r in rows}
    if not {'0','1','2','3','4'}<=values or not values<={'0','1','2','3','4','augmentation'}:
        raise ValueError('Fixed base folds 0..4 required; optional augmentation enters training only')
    return {role:[i for i,r in enumerate(rows) if condition(r['fold'])] for role,condition in [
        ('train',lambda f:f not in {str(fold),str((fold+1)%5)}),
        ('valid',lambda f:f==str((fold+1)%5)),('test',lambda f:f==str(fold))]}

def initialize(task,path,variant,torch):
    state=torch.load(path,map_location='cpu');saved=state.get('model',state);target=task.state_dict()
    missing=sorted(set(target)-set(saved));discarded=sorted(set(saved)-set(target))
    if missing or discarded:
        raise ValueError(f'Unexpected checkpoint keys: missing={missing}, discarded={discarded}')
    task.load_state_dict({k:saved[k] for k in target},strict=True)
    return dict(source_sha256=sha256(path),loaded_keys=len(target),discarded_keys=discarded)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',required=True);p.add_argument('--graph-root',default='.')
    p.add_argument('--config',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--mode',choices=['pretrain','cv'],required=True)
    p.add_argument('--fold',type=int,choices=range(5));p.add_argument('--init-checkpoint')
    p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=1024)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--resume',action='store_true')
    p.add_argument('--allow-benchmark-augmentation',action='store_true')
    p.add_argument('--smoke-test',action='store_true',help='Eight microbatches and an optimizer update; save no trained weights')
    a=p.parse_args()
    import yaml
    cfg=yaml.safe_load(Path(a.config).read_text());options=cfg['training'];rows=read_rows(a.manifest)
    if a.mode=='cv' and a.fold is None:p.error('--fold is required in cv mode')
    if a.mode=='pretrain' and a.fold is not None:p.error('Full pretraining does not select a fold')
    parts=split(rows,a.fold) if a.mode=='cv' else {'train':list(range(len(rows)))}
    added=sum(r.get('fold')=='augmentation' for r in rows)
    if a.mode=='cv':
        if added and not a.allow_benchmark_augmentation:p.error('Known exposure: add --allow-benchmark-augmentation for the historical protocol')
        if len(rows)-added!=int(options.get('expected_base_records',4075)):raise ValueError('Expected4075 unchanged base measurements')
        if added!=int(options.get('expected_augmentation_records',950)):raise ValueError('Augmentation count disagrees with selected config')
    elif len(rows)!=int(options.get('expected_records',199229)):raise ValueError('Wrong pretraining record count')
    if a.mode=='cv' and not a.init_checkpoint and not a.dry_run:p.error('Supply the matching MegaScale Full pretraining checkpoint')
    variant=cfg['task']['model']['model'].get('variant','full')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').exists() and not a.dry_run:raise FileExistsError('Completed run already exists')
    if not a.dry_run and not a.resume and any((out/name).exists() for name in ['best.pth','last.pth']):raise FileExistsError('Existing partial run: use --resume or a new output directory')
    if a.smoke_test and any((out/name).exists() for name in ['best.pth','last.pth']):raise FileExistsError('Use a separate output directory for a smoke check')
    write_json(out/'plan.json',dict(mode=a.mode,fold=a.fold,variant=variant,
        split_counts={k:len(v) for k,v in parts.items()},manifest_sha256=sha256(a.manifest),
        config_sha256=sha256(a.config),training=options,augmentation_records=added,
        implementation='Checkpoint-compatible reconstruction; historical optimization trajectory not certified'))
    if a.dry_run:
        print(json.dumps({k:len(v) for k,v in parts.items()}));return
    if any(not r.get('graph_file') for r in rows):raise ValueError('Prepare strict input graphs before training')
    import torch
    from torchdrug import core,data,utils
    from xuanwu import model,prediction
    from xuanwu.compat import install
    from xuanwu.dataset import GraphManifestDataset
    from xuanwu.metrics import regression
    install();torch.set_num_threads(int(options.get('num_threads',4)))
    seed=a.seed+(a.fold if a.mode=='cv' else 0)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    device=torch.device(a.device);task=core.Configurable.load_config_dict(cfg['task']).to(device)
    initialization=initialize(task,a.init_checkpoint,variant,torch) if a.init_checkpoint else dict(source='random initialization')
    train_labels=torch.tensor([float(rows[i]['ddg']) for i in parts['train']])
    with torch.no_grad():task.mean.fill_(float(train_labels.mean()));task.std.fill_(float(train_labels.std()));task.weight.fill_(1.)
    if not torch.isfinite(task.std).all() or float(task.std)<=0:raise ValueError('Invalid train-only label variance')
    write_json(out/'initialization.json',initialization)
    write_json(out/'normalization.json',dict(mean=float(task.mean),std=float(task.std),loss='MSE / train variance',prediction='Raw physical DDG; no inverse normalization'))
    dataset=GraphManifestDataset(a.manifest,a.graph_root)
    optimizer=torch.optim.Adam(task.parameters(),lr=float(options['learning_rate']),weight_decay=float(options.get('weight_decay',0)))
    accumulation=int(options.get('gradient_accumulation',8));epochs=int(options['max_epochs']);patience=int(options.get('patience',5))
    batch_size=int(options.get('batch_size',1))
    if accumulation<1 or batch_size<1 or epochs<1 or patience<1:raise ValueError('Positive batch, epoch and patience counts required')
    if a.smoke_test and a.resume:p.error('Smoke checks cannot resume formal runs')
    history=[];best=float('inf');best_epoch=None;stale=0;start_epoch=1
    if a.resume and (out/'last.pth').exists():
        state=torch.load(out/'last.pth',map_location='cpu')
        if state['manifest_sha256']!=sha256(a.manifest) or state['config_sha256']!=sha256(a.config):raise ValueError('Resume data/config mismatch')
        if state['fold']!=a.fold or state['mode']!=a.mode or state['seed']!=seed:raise ValueError('Resume fold/mode/seed mismatch')
        task.load_state_dict(state['model'],strict=True);optimizer.load_state_dict(state['optimizer'])
        history=state['history'];best=state['best'];best_epoch=state['best_epoch'];stale=state['stale'];start_epoch=state['epoch']+1
        random.setstate(state['rng_python']);np.random.set_state(state['rng_numpy']);torch.set_rng_state(state['rng_torch'])
        if device.type=='cuda':torch.cuda.set_rng_state_all(state['rng_cuda'])
    def loader(indices):
        return data.DataLoader(torch.utils.data.Subset(dataset,indices),batch_size=batch_size,shuffle=False,num_workers=0)
    def move(batch):return utils.cuda(batch,device=device) if device.type=='cuda' else batch
    def evaluate(indices):
        task.eval();records=[]
        with torch.no_grad():
            for batch in loader(indices):
                batch=move(batch);values=task.predict(batch)
                if not torch.isfinite(values).all():raise FloatingPointError('Nonfinite predictions')
                for i,value in zip(batch['index'].cpu().tolist(),values.cpu().tolist()):
                    records.append(dict(id=rows[i]['id'],ddg_true=float(rows[i]['ddg']),prediction=float(value)))
        return regression([r['ddg_true'] for r in records],[r['prediction'] for r in records]),records
    def save(epoch,path):
        state=dict(model=task.state_dict(),optimizer=optimizer.state_dict(),epoch=epoch,history=history,
            best=best,best_epoch=best_epoch,stale=stale,mode=a.mode,variant=variant,fold=a.fold,seed=seed,
            manifest_sha256=sha256(a.manifest),config_sha256=sha256(a.config),
            rng_python=random.getstate(),rng_numpy=np.random.get_state(),rng_torch=torch.get_rng_state(),
            rng_cuda=torch.cuda.get_rng_state_all() if device.type=='cuda' else None)
        temp=out/(path+'.tmp');torch.save(state,temp);temp.replace(out/path)
    if a.smoke_test:
        task.train();indices=parts['train'][:8*batch_size];optimizer.zero_grad(set_to_none=True)
        for batch in loader(indices):
            batch=move(batch);prediction=task.predict(batch)
            loss=(((prediction-batch['ddG'].float())/task.std[0])**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite smoke loss')
            (loss*len(prediction)/len(indices)).backward()
        norm=torch.nn.utils.clip_grad_norm_(task.parameters(),float('inf'),error_if_nonfinite=True)
        optimizer.step()
        write_json(out/'smoke_test.json',dict(status='PASS',records=len(indices),optimizer_steps=1,
            finite_gradient_norm=float(norm),trained_weights_saved=False,formal_training=False))
        print('SMOKE PASS; no trained weights saved',flush=True);return
    if a.mode=='cv' and not history:
        valid,pred=evaluate(parts['valid']);best=valid['mae'];best_epoch=0
        history.append(dict(epoch=0,train_loss=None,**{'valid_'+k:v for k,v in valid.items()}))
        save(0,'best.pth');save(0,'last.pth');write_rows(out/'best_validation_predictions.csv',pred)
    for epoch in range(start_epoch,epochs+1):
        if a.mode=='cv' and stale>=patience:break
        g=torch.Generator().manual_seed(seed+epoch*100003)
        indices=[parts['train'][j] for j in torch.randperm(len(parts['train']),generator=g).tolist()]
        task.train();optimizer.zero_grad(set_to_none=True);loss_sum=0
        microbatches=loader(indices)
        for step,batch in enumerate(microbatches):
            batch=move(batch);prediction=task.predict(batch);loss=(((prediction-batch['ddG'].float())/task.std[0])**2).mean()
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite training loss')
            group_start=(step//accumulation)*accumulation*batch_size
            denominator=min(accumulation*batch_size,len(indices)-group_start)
            (loss*len(prediction)/denominator).backward();loss_sum+=float(loss.detach())*len(prediction)
            if (step+1)%accumulation==0 or step+1==len(microbatches):
                torch.nn.utils.clip_grad_norm_(task.parameters(),float('inf'),error_if_nonfinite=True)
                optimizer.step();optimizer.zero_grad(set_to_none=True)
            if (step+1)%100==0:print('epoch',epoch,'samples',step+1,'/',len(indices),flush=True)
        row=dict(epoch=epoch,train_loss=loss_sum/len(indices))
        if a.mode=='cv':
            valid,pred=evaluate(parts['valid']);row.update({'valid_'+k:v for k,v in valid.items()})
            improved=valid['mae']<best
            if improved:best=valid['mae'];best_epoch=epoch;stale=0
            else:stale+=1
        history.append(row)
        if a.mode=='cv' and improved:save(epoch,'best.pth');write_rows(out/'best_validation_predictions.csv',pred)
        save(epoch,'last.pth');write_rows(out/'history.csv',history)
    if a.mode=='cv':
        task.load_state_dict(torch.load(out/'best.pth',map_location='cpu')['model'],strict=True)
        metrics,pred=evaluate(parts['test']);write_rows(out/'test_predictions.csv',pred)
        write_json(out/'result.json',dict(mode=a.mode,fold=a.fold,variant=variant,best_epoch=best_epoch,
            test_metrics=metrics,manifest_sha256=sha256(a.manifest),config_sha256=sha256(a.config)))
    else:
        save(epochs,'final_model.pth');write_json(out/'result.json',dict(mode=a.mode,epochs=epochs,
            records=len(rows),manifest_sha256=sha256(a.manifest),selection='Fixed full-data pretraining epochs; no external selection'))

if __name__=='__main__':main()
