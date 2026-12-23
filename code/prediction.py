import torch
from torch import nn
from torchdrug import core,layers
from torchdrug.core import Registry as R

@R.register("models.XuanWuHead")
class AntisymmetricHead(nn.Module, core.Configurable):
    def __init__(self, model, num_mlp_layer=2):
        super().__init__()
        self.model=model
        self.mlp=layers.MLP(model.output_dim*2,[model.output_dim]*(num_mlp_layer-1)+[1])
    def forward(self,batch):
        mt=self.model(batch['mutant'],batch['mutant'].node_feature.float())['graph_feature']
        wt=self.model(batch['wild_type'],batch['wild_type'].node_feature.float())['graph_feature']
        return {'ddG':self.mlp(torch.cat([mt,wt],-1))-self.mlp(torch.cat([wt,mt],-1))}

@R.register("tasks.XuanWuPrediction")
class PredictionTask(nn.Module,core.Configurable):
    def __init__(self,model,graph_construction_model):
        super().__init__()
        self.model=model
        self.graph_construction_model=graph_construction_model
        # Preserve saved task buffers. The historical predict() returns the
        # antisymmetric head output directly without inverse normalization.
        self.register_buffer('mean',torch.zeros(1))
        self.register_buffer('std',torch.ones(1))
        self.register_buffer('weight',torch.ones(1))
    def predict(self,batch):
        batch=dict(batch)
        for key in ['wild_type','mutant']:
            batch[key]=self.graph_construction_model(batch[key])
        return self.model(batch)['ddG'].view(-1)
