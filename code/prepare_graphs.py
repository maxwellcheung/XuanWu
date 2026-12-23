import _bootstrap
import argparse,torch
from pathlib import Path
from xuanwu.dataset import StructureDataset
from xuanwu.io import write_rows
def main():
    p=argparse.ArgumentParser()
    for name in ['table','structure-root','esm-dir','output-dir']:p.add_argument('--'+name,required=True)
    p.add_argument('--alignment',choices=['strict','legacy_prefix'],default='strict')
    a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    d=StructureDataset(a.table,a.structure_root,a.esm_dir,a.alignment);manifest=[]
    for i,row in enumerate(d.rows):
        x=d[i];name=f'graph_{i:06d}.pt';torch.save({k:x[k] for k in ['wild_type','mutant']},out/name)
        item=dict(row,id=row.get('id') or row.get('mutation') or row.get('name') or str(i),graph_file=name,alignment=a.alignment)
        manifest.append(item)
    write_rows(out/'manifest.csv',manifest);print('Built',len(manifest),'graphs')
if __name__=='__main__':main()
