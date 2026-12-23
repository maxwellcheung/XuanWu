import _bootstrap
import argparse,statistics
from xuanwu.io import read_rows,write_rows,write_json
from xuanwu.metrics import regression

def main():
    p=argparse.ArgumentParser();p.add_argument('--predictions',nargs='+',required=True)
    p.add_argument('--mode',choices=['oof','ensemble'],required=True);p.add_argument('--output-prefix',required=True);a=p.parse_args()
    tables=[read_rows(path) for path in a.predictions]
    if a.mode=='ensemble':
        ids=[r['id'] for r in tables[0]]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate prediction IDs')
        mappings=[{r['id']:r for r in table} for table in tables]
        if any(len(m)!=len(ids) or set(m)!=set(ids) for m in mappings):raise ValueError('Ensemble IDs disagree')
        result=[]
        for identifier in ids:
            y=float(mappings[0][identifier]['ddg_true'])
            if any(float(m[identifier]['ddg_true'])!=y for m in mappings):raise ValueError('Reference labels disagree')
            values=[float(m[identifier]['prediction']) for m in mappings]
            result.append(dict(id=identifier,ddg_true=y,prediction=statistics.mean(values)))
    else:
        result=[row for table in tables for row in table]
        if len({r['id'] for r in result})!=len(result):raise ValueError('OOF IDs overlap')
    metrics=regression([float(r['ddg_true']) for r in result],[float(r['prediction']) for r in result])
    report=dict(mode=a.mode,models_or_folds=len(tables),metrics=metrics)
    if a.mode=='oof':
        per_fold=[regression([float(r['ddg_true']) for r in t],[float(r['prediction']) for r in t]) for t in tables]
        report['fold_metrics']=per_fold;report['equal_fold_mean_sample_sd']={}
        for metric in ['mae','rmse','pearsonr','spearmanr']:
            vals=[r[metric] for r in per_fold]
            report['equal_fold_mean_sample_sd'][metric]=dict(mean=statistics.mean(vals),sample_sd=statistics.stdev(vals) if len(vals)>1 else None) if all(v is not None for v in vals) else None
    write_rows(a.output_prefix+'_predictions.csv',result);write_json(a.output_prefix+'_metrics.json',report)
    print(report)

if __name__=='__main__':main()
