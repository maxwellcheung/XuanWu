"""Optional FoldX4 paired WT/MT preparation; FoldX binaries are not redistributed."""
import _bootstrap
import argparse,shutil,subprocess,json,re,math
from pathlib import Path
from xuanwu.io import read_rows,write_rows,write_json,sha256
from xuanwu.vocabulary import ATOM_TYPES
AA=dict(zip(['ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU','MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR'],'ACDEFGHIKLMNPQRSTVWY'))

def clean(source,target,expected,chain):
    lines=[];sequence=[];seen=set()
    for line in source.read_text().splitlines(True):
        if not line.startswith('ATOM') or line[21]!=chain or line[12:16].strip() not in ATOM_TYPES:continue
        residue=line[17:20].strip()
        if residue not in AA:raise ValueError('Noncanonical residue in '+str(source))
        lines.append(line)
        if line[12:16].strip()=='CA':
            key=line[21:27]
            if key in seen:raise ValueError('Duplicate CA / alternate conformer; curate first')
            seen.add(key);sequence.append(AA[residue])
    if ''.join(sequence)!=expected:raise ValueError('FoldX PDB sequence mismatch: '+str(source))
    target.write_text(''.join(lines)+'END\n')

def main():
    p=argparse.ArgumentParser();p.add_argument('--table',required=True);p.add_argument('--wt-pdb',required=True)
    p.add_argument('--foldx',required=True);p.add_argument('--rotabase',required=True);p.add_argument('--output-dir',required=True)
    p.add_argument('--ph',type=float,default=7.);p.add_argument('--temperature',type=float,default=298.)
    p.add_argument('--ion-strength',type=float,default=.05);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    rows=read_rows(a.table)
    if not rows:raise ValueError('Empty mutation table')
    wt_sequences={r['wt_seq'] for r in rows}
    if len(wt_sequences)!=1:raise ValueError('One reference WT per invocation; split multi-protein tables first')
    lines=[]
    for row in rows:
        chain=row['chain'];wt=row['wt_seq'];mt=row['mut_seq']
        differences=[i for i,(x,y) in enumerate(zip(wt,mt)) if x!=y]
        if len(wt)!=len(mt) or len(differences)!=1:raise ValueError('Expected a single substitution')
        i=differences[0];position=row.get('pdb_position') or row.get('position')
        if len(chain)!=1 or not re.fullmatch(r'\d+',str(position)) or int(position)<1:raise ValueError('Supply a positive integer FoldX PDB residue position')
        lines.append(wt[i]+chain+str(position)+mt[i]+';\n')
    out=Path(a.output_dir);out.mkdir(parents=True,exist_ok=False)
    binary=Path(a.foldx).resolve();rotabase=Path(a.rotabase).resolve();wt_path=Path(a.wt_pdb).resolve()
    common=[f'--pH={a.ph}',f'--ionStrength={a.ion_strength}',f'--temperature={a.temperature}','--pdbHydrogens=0','--pdbDummys=0']
    commands=[[str(binary),'--command=RepairPDB','--pdb=reference.pdb']+common,
        [str(binary),'--command=BuildModel','--pdb=reference_Repair.pdb','--mutant-file=individual_list.txt','--numberOfRuns=1','--out-pdb=1']+common]
    write_json(out/'plan.json',dict(records=len(rows),commands=commands,mutation_tokens=lines,
        WT_MT_policy='Use mutation-specific WT_reference_Repair_i.pdb and reference_Repair_i.pdb'))
    if a.dry_run:print('FoldX plan written; no FoldX commands executed');return
    for path in [binary,rotabase,wt_path]:
        if not path.is_file():raise FileNotFoundError(path)
    work=out/'work';work.mkdir();shutil.copy2(wt_path,work/'reference.pdb');shutil.copy2(rotabase,work/'rotabase.txt')
    (work/'individual_list.txt').write_text(''.join(lines))
    for name,command in zip(['repair','build'],commands):
        with (out/(name+'.log')).open('w') as handle:subprocess.run(command,cwd=work,stdout=handle,stderr=subprocess.STDOUT,check=True)
    structures=out/'structures';structures.mkdir();normalized=[]
    for i,row in enumerate(rows,1):
        record=dict(row);record['wt_pdb']=f'wt_{i:05d}.pdb';record['mut_pdb']=f'mut_{i:05d}.pdb'
        clean(work/f'WT_reference_Repair_{i}.pdb',structures/record['wt_pdb'],row['wt_seq'],row['chain'])
        clean(work/f'reference_Repair_{i}.pdb',structures/record['mut_pdb'],row['mut_seq'],row['chain'])
        # Original PDB numbers are retained; strict parsing still verifies full sequence correspondence.
        record['position_mode']='pdb_number';record['position']=row.get('pdb_position') or row['position']
        normalized.append(record)
    write_rows(out/'mutations.csv',normalized)
    write_json(out/'provenance.json',dict(foldx_sha256=sha256(binary),rotabase_sha256=sha256(rotabase),
        wt_pdb_sha256=sha256(wt_path),numberOfRuns=1,records=len(rows),pH=a.ph,temperature_K=a.temperature,ionStrength=a.ion_strength))
if __name__=='__main__':main()
