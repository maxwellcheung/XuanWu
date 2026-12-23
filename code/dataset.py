import hashlib,torch
from pathlib import Path
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchdrug import data
from rdkit import Chem
from .io import read_rows
from .vocabulary import ATOM_TYPE_COUNT
from .compat import install
install()

def load_protein(path):
    try:return data.Protein.from_pdb(str(path))
    except ValueError:
        molecule=Chem.MolFromPDBFile(str(path),sanitize=False)
        if molecule is None:raise
        return data.Protein.from_molecule(molecule)

def filter_chain(graph,chain):
    code=graph.alphabet2id[chain]
    mask=graph.chain_id==code
    if not mask.any():
        available=torch.unique(graph.chain_id)
        if len(available)!=1:raise ValueError(f'Chain {chain} not available')
        mask=graph.chain_id==available[0]
    return graph.subresidue(mask)

def add_features(graph,embedding,position,chain,alignment='strict',position_mode='pdb_number'):
    if len(embedding)!=int(graph.num_residue):
        if alignment!='legacy_prefix':
            raise ValueError('Resolved residues and ESM sequence differ. Use audited sequence mapping or explicit legacy_prefix reproduction mode.')
        repaired=embedding.new_zeros(int(graph.num_residue),embedding.shape[1])
        n=min(len(embedding),len(repaired));repaired[:n]=embedding[:n];embedding=repaired
    residue_feature=F.one_hot(graph.residue_type,len(data.Protein.residue2id)+1)
    base=torch.cat([F.one_hot(graph.atom_name,ATOM_TYPE_COUNT),residue_feature[graph.atom2residue]],-1)
    if position_mode=='sequence_index':
        if not 1<=int(position)<=int(graph.num_residue):raise ValueError('Sequence position outside resolved structure')
        selected=torch.zeros(int(graph.num_residue),dtype=torch.bool,device=graph.device)
        selected[int(position)-1]=True
    elif position_mode=='pdb_number':
        selected=(graph.residue_number==int(position))&(graph.chain_id==graph.alphabet2id[chain])
    else:raise ValueError('Unknown position_mode')
    if not selected.any():raise ValueError(f'Mutation residue {position} missing')
    with graph.node():
        graph.is_mutation=selected[graph.atom2residue]
        graph.node_feature=torch.cat([base,embedding[graph.atom2residue]],-1)
    with graph.residue():graph.residue_feature=residue_feature
    return graph

class StructureDataset(Dataset):
    def __init__(self,table,structure_root,esm_dir,alignment='strict'):
        self.rows=read_rows(table);self.structure_root=Path(structure_root);self.esm_dir=Path(esm_dir);self.alignment=alignment
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];result={}
        chain=row.get('chain') or 'A';position=int(row.get('position') or row.get('actual_pos'))
        position_mode=row.get('position_mode') or 'pdb_number'
        if self.alignment=='legacy_prefix':
            position=int(row.get('pdb_position') or row.get('actual_pos') or position)
            position_mode='pdb_number'
        for role,col,seqcol,subdir in [('wild_type','wt_pdb','wt_seq','wt_pdb'),('mutant','mut_pdb','mut_seq','mut_pdb')]:
            name=row.get(col)
            if not name:name=subdir+'/'+row['wt' if role=='wild_type' else 'mut']+'.pdb'
            graph=filter_chain(load_protein(self.structure_root/name),chain)
            seq=row[seqcol];key=hashlib.sha256(seq.encode()).hexdigest()
            payload=torch.load(self.esm_dir/(key+'.pt'),map_location='cpu')
            if payload.get('seq')!=seq:raise ValueError('ESM sequence mismatch')
            if self.alignment=='strict' and graph.to_sequence()!=seq:raise ValueError('PDB sequence mismatch')
            result[role]=add_features(graph,payload['embedding'],position,chain,self.alignment,position_mode)
        result['index']=index
        return result

class GraphManifestDataset(Dataset):
    def __init__(self,manifest,graph_root,require_labels=True):
        self.rows=read_rows(manifest);self.graph_root=Path(graph_root)
        if not self.rows or (require_labels and any('ddg' not in r or r['ddg']=='' for r in self.rows)):
            raise ValueError('Training requires measured ddg labels. ΔTm labels are not regression targets.')
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index];payload=torch.load(self.graph_root/row['graph_file'],map_location='cpu')
        result=dict(wild_type=payload['wild_type'].clone(),mutant=payload['mutant'].clone(),index=index)
        if row.get('ddg','')!='':result['ddG']=float(row['ddg'])
        return result

class MemoryCachedDataset(Dataset):
    """Optional immutable CPU input cache for repeated checkpoint evaluation."""
    def __init__(self,dataset):
        self.dataset=dataset;self.rows=dataset.rows;self.cache={}
    def __len__(self):return len(self.dataset)
    def __getitem__(self,index):
        if index not in self.cache:self.cache[index]=self.dataset[index]
        return {key:(value.clone() if hasattr(value,'clone') else value) for key,value in self.cache[index].items()}
