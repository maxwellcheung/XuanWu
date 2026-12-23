import numpy as np
from scipy.stats import pearsonr,spearmanr
from sklearn.metrics import roc_auc_score,average_precision_score,matthews_corrcoef

def regression(target,prediction):
    y=np.asarray(target,dtype=float);p=np.asarray(prediction,dtype=float)
    if y.shape!=p.shape or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('Invalid prediction/target vectors')
    valid=len(y)>1 and np.ptp(y)>0 and np.ptp(p)>0
    return dict(n=len(y),mae=float(abs(p-y).mean()),rmse=float(np.sqrt(((p-y)**2).mean())),
                pearsonr=float(pearsonr(y,p)[0]) if valid else None,
                spearmanr=float(spearmanr(y,p)[0]) if valid else None)

def screening(target,ddg):
    y=np.asarray(target,dtype=int);p=np.asarray(ddg,dtype=float)
    if len(y)!=len(p) or not np.isfinite(p).all() or not set(y)<=set([0,1]):raise ValueError('Invalid binary labels or predictions')
    c=p<0;positive=int(sum(y));negative=len(y)-positive
    tp=int(sum(c&(y==1)));fp=int(sum(c&(y==0)));tn=int(sum((~c)&(y==0)));fn=int(sum((~c)&(y==1)))
    recall=tp/positive if positive else None;specificity=tn/negative if negative else None
    return dict(n=len(y),predicted_stabilizing=int(sum(c)),tp=tp,fp=fp,tn=tn,fn=fn,
                precision=tp/(tp+fp) if tp+fp else None,recall=recall,specificity=specificity,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
                mcc=float(matthews_corrcoef(y,c)),accuracy=float(np.mean(c==y)),
                balanced_accuracy=(recall+specificity)/2 if recall is not None and specificity is not None else None,
                auroc=float(roc_auc_score(y,-p)) if positive and negative else None,
                average_precision=float(average_precision_score(y,-p)) if positive else None)

def retrospective_ranking(rows):
    """Keep all candidates and positive-only rankings separate. Input order breaks ties."""
    from scipy.stats import hypergeom
    result={}
    for name,candidates in [('all85',rows),('positive21',[r for r in rows if float(r['delta_tm_C'])>=1.5])]:
        if not candidates:continue
        k=min(10,len(candidates));predicted=sorted(candidates,key=lambda r:float(r['ensemble_ddg']))[:k]
        experimental=sorted(candidates,key=lambda r:-float(r['delta_tm_C']))[:k]
        common=sorted({r['mutation'] for r in predicted}&{r['mutation'] for r in experimental})
        result[name]=dict(candidate_n=len(candidates),precision_at_10=sum(float(r['delta_tm_C'])>=1.5 for r in predicted)/k,
            experimental_top10_overlap=len(common),overlap_mutations=common,random_overlap_expectation=k*k/len(candidates),
            hypergeometric_overlap_pvalue=float(hypergeom.sf(len(common)-1,len(candidates),k,k)),
            predicted_top10=[dict(mutation=r['mutation'],delta_tm_C=float(r['delta_tm_C']),ensemble_ddg=float(r['ensemble_ddg']),experimental_class=r['experimental_class']) for r in predicted])
    return result
