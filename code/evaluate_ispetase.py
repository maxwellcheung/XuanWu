"""Score fixed ΔΔG<0 calls against the measured ΔTm>=1.5°C criterion."""
import _bootstrap
import argparse,numpy as np
from pathlib import Path
from xuanwu.io import read_rows,write_rows,write_json
from xuanwu.metrics import screening,retrospective_ranking
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--predictions',required=True);parser.add_argument('--output-dir',required=True)
    a=parser.parse_args();rows=read_rows(a.predictions);out=Path(a.output_dir)
    if not rows:raise ValueError('Empty prediction table')
    y=np.array([int(float(r['delta_tm_C'])>=1.5) for r in rows]);models={}
    for col in [f'fold_{i}_ddg' for i in range(5)]+['ensemble_ddg']:
        p=np.array([float(r[col]) for r in rows]);result=screening(y,p);result['class_stratified']={}
        for name in ['Stabilizing','Near-neutral','Destabilizing']:
            mask=np.array([r['experimental_class']==name for r in rows])
            result['class_stratified'][name]=dict(n=int(sum(mask)),predicted_stabilizing=int(sum(p[mask]<0)),predicted_stabilizing_fraction=float(np.mean(p[mask]<0)) if sum(mask) else None)
        models[col]=result
    for i,r in enumerate(rows):
        values=np.array([float(r[f'fold_{j}_ddg']) for j in range(5)])
        if abs(values.mean()-float(r['ensemble_ddg']))>1e-10:raise ValueError('Ensemble is not the five-model mean')
        r['experimental_stabilizing']=int(y[i]);r['predicted_stabilizing']=int(float(r['ensemble_ddg'])<0)
        r['stabilizing_score']=-float(r['ensemble_ddg'])
        r['confusion_category']=('TP' if r['predicted_stabilizing'] else 'FN') if y[i] else ('FP' if r['predicted_stabilizing'] else 'TN')
    write_json(out/'ranking_metrics.json',retrospective_ranking(rows))
    write_json(out/'classification_metrics.json',dict(status='COMPLETE',sign_rule='ensemble_ddg < 0',experimental_positive='delta_tm_C >= 1.5',models=models))
    write_rows(out/'predictions_classified.csv',rows)
    print(models['ensemble_ddg'])
if __name__=='__main__':main()
