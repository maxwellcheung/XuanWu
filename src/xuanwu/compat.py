import torch
from torchdrug import utils
from torchdrug.layers.geometry import function
_RADIUS_ORIGINAL=function.radius_graph
def _radius_with_cap(*args,**kwargs):
    edges=_RADIUS_ORIGINAL(*args,**kwargs)
    target=edges[1]
    n=len(args[0]) if args else len(kwargs['x'])
    counts=torch.bincount(target,minlength=n)
    offsets=counts.cumsum(0)-counts
    rank=torch.arange(len(target),device=target.device)-offsets[target]
    return edges[:,rank<kwargs.get('max_num_neighbors',32)]
def install():
    if not getattr(function.radius_graph,'_xuanwu_compat',False):
        _radius_with_cap._xuanwu_compat=True
        function.radius_graph=_radius_with_cap
    utils.sparse_coo_tensor=lambda indices,values,size:torch.sparse_coo_tensor(indices,values,size).coalesce()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
