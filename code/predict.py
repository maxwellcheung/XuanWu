import _bootstrap
import argparse
from pathlib import Path
from xuanwu.io import write_rows,write_json,load_task,sha256
from xuanwu.checkpoints import resolve_folds

def main():
    p=argparse.ArgumentParser(description=__doc__)
    source=p.add_mutually_exclusive_group(required=True)
    source.add_argument('--table');source.add_argument('--graph-manifest')
    p.add_argument('--structure-root');p.add_argument('--esm-dir');p.add_argument('--graph-root')
    weights=p.add_mutually_exclusive_group(required=True)
    weights.add_argument('--checkpoint-dir');weights.add_argument('--checkpoints',nargs=5)
    p.add_argument('--config',default=str(_bootstrap.ROOT/'configs/inference.yaml'))
    p.add_argument('--output',required=True);p.add_argument('--device',default='cpu')
    p.add_argument('--num-threads',type=int,default=4);p.add_argument('--cache-graphs',action='store_true')
    p.add_argument('--alignment',choices=['strict','legacy_prefix'],default='strict');a=p.parse_args()
    if a.table and (not a.structure_root or not a.esm_dir):p.error('--table requires --structure-root and --esm-dir')
    import torch,numpy as np
    from torchdrug import data,utils
    from xuanwu.dataset import StructureDataset,GraphManifestDataset,MemoryCachedDataset
    torch.set_num_threads(a.num_threads);device=torch.device(a.device)
    checkpoints=resolve_folds(a.checkpoint_dir) if a.checkpoint_dir else list(map(Path,a.checkpoints))
    if a.table:dataset=StructureDataset(a.table,a.structure_root,a.esm_dir,a.alignment)
    else:dataset=GraphManifestDataset(a.graph_manifest,a.graph_root or str(Path(a.graph_manifest).resolve().parent),require_labels=False)
    if not dataset.rows:raise ValueError('Empty inference table')
    if a.cache_graphs:dataset=MemoryCachedDataset(dataset)
    rows=[dict(row) for row in dataset.rows];predictions=[];metadata=[]
    for fold,checkpoint in enumerate(checkpoints):
        task=load_task(a.config,checkpoint,device);values=[]
        with torch.no_grad():
            for batch in data.DataLoader(dataset,batch_size=1,shuffle=False,num_workers=0):
                if device.type=='cuda':batch=utils.cuda(batch,device=device)
                value=task.predict(batch)
                if not torch.isfinite(value).all():raise FloatingPointError('Nonfinite predictions')
                values.extend(value.cpu().tolist())
        assert len(values)==len(rows)
        predictions.append(values);metadata.append(dict(fold=fold,filename=checkpoint.name,sha256=sha256(checkpoint)))
        print('Fold',fold,':',len(values),'predictions',flush=True)
        del task
        if device.type=='cuda':torch.cuda.empty_cache()
    matrix=np.asarray(predictions).T
    for i,row in enumerate(rows):
        row['id']=row.get('id') or row.get('mutation') or row.get('name') or str(i)
        for fold in range(5):row[f'fold_{fold}_ddg']=float(matrix[i,fold])
        row['ensemble_ddg']=float(matrix[i].mean());row['fold_prediction_sd']=float(matrix[i].std(ddof=1))
        row['predicted_stabilizing']=int(row['ensemble_ddg']<0)
    write_rows(a.output,rows)
if __name__=='__main__':main()
