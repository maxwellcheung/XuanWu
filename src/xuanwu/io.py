import csv,gzip,json,hashlib
from pathlib import Path
def read_rows(path):
    path=Path(path)
    with (gzip.open(path,'rt',newline='') if path.suffix=='.gz' else path.open(newline='')) as handle:
        return list(csv.DictReader(handle))
def write_rows(path,rows):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False)+'\n')
def sha256(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load_task(config_path,checkpoint,device):
    import yaml,torch
    from torchdrug import core
    from . import model,prediction
    from .compat import install
    install()
    config=yaml.safe_load(Path(config_path).read_text())
    task=core.Configurable.load_config_dict(config['task'])
    state=torch.load(checkpoint,map_location='cpu')
    task.load_state_dict(state['model'] if 'model' in state else state,strict=True)
    task.to(device).eval()
    return task
