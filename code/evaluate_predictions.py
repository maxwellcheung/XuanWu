import _bootstrap
import argparse,numpy as np
from xuanwu.io import read_rows,write_rows,write_json
from xuanwu.metrics import regression
def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',required=True);p.add_argument('--output',required=True)
    p.add_argument('--reference-precision',choices=['float64','float32'],default='float64');a=p.parse_args()
    rows=read_rows(a.predictions)
    if not rows or any(r.get('ddg','')=='' for r in rows):raise ValueError('Measured DDG required. Use evaluate_ispetase.py for DeltaTm classification.')
    y=np.array([float(r['ddg']) for r in rows])
    if a.reference_precision=='float32':y=y.astype(np.float32).astype(float)
    matrix=np.array([[float(r[f'fold_{i}_ddg']) for i in range(5)] for r in rows])
    mean=matrix.mean(1)
    if not np.allclose(mean,[float(r['ensemble_ddg']) for r in rows],rtol=0,atol=1e-12):raise ValueError('Incorrect ensemble mean')
    metrics=[]
    for model,values in [(f'fold_{i}',matrix[:,i]) for i in range(5)]+[('ensemble',mean)]:
        metrics.append(dict(model=model,**regression(y,values)))
    write_rows(a.output,metrics)
    write_json(a.output+'.metadata.json',dict(reference_precision=a.reference_precision,aggregation='Mean predictions first; correlations are not averaged'))
    print(metrics[-1])
if __name__=='__main__':main()
