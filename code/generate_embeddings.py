import _bootstrap
import argparse,hashlib,torch
from pathlib import Path
import esm
from xuanwu.io import read_rows,write_json
def main():
    p=argparse.ArgumentParser();p.add_argument('--table',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--model-checkpoint',required=True);p.add_argument('--device',default='cuda:0' if torch.cuda.is_available() else 'cpu');p.add_argument('--batch-size',type=int,default=8)
    a=p.parse_args();out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=True)
    sequences={}
    for row in read_rows(a.table):
        for key in ['wt_seq','mut_seq']:
            seq=row[key];sequences[hashlib.sha256(seq.encode()).hexdigest()]=seq
    pending=[]
    for h,seq in sequences.items():
        path=out/(h+'.pt')
        if path.exists():
            saved=torch.load(path,map_location='cpu')
            if saved.get('seq')!=seq:raise ValueError('Existing feature sequence mismatch')
        else:pending.append((h,seq))
    if pending:
        model,alphabet=esm.pretrained.load_model_and_alphabet_local(a.model_checkpoint);model.eval().to(a.device);converter=alphabet.get_batch_converter()
        with torch.no_grad():
            for start in range(0,len(pending),a.batch_size):
                batch=pending[start:start+a.batch_size];_,_,tokens=converter(batch)
                rep=model(tokens.to(a.device),repr_layers=[30],return_contacts=False)['representations'][30]
                for i,(h,seq) in enumerate(batch):
                    embedding=rep[i,1:len(seq)+1].cpu().half().clone()
                    assert tuple(embedding.shape)==(len(seq),640) and torch.isfinite(embedding).all()
                    torch.save(dict(seq=seq,embedding=embedding),out/(h+'.pt'))
                print('Completed',min(start+a.batch_size,len(pending)),'/',len(pending),flush=True)
    write_json(out/'manifest.json',dict(model='esm2_t30_150M_UR50D',layer=30,sequences=len(sequences),dimension=640))
if __name__=='__main__':main()
