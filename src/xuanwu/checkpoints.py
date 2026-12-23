from pathlib import Path
from .io import sha256

def resolve_folds(directory):
    root=Path(directory);result=[]
    for fold in range(5):
        candidates=[root/f'fold_{fold}.pth',root/f'fold_{fold}'/'best_model.pth',root/f'fold_{fold}'/'best.pth']
        found=[p for p in candidates if p.is_file()]
        if not found:raise FileNotFoundError(f'No checkpoint for fold {fold}; expected one of {candidates}')
        if len(found)>1 and len({sha256(p) for p in found})>1:raise ValueError(f'Ambiguous fold {fold} weights: {found}')
        result.append(found[0])
    return result
