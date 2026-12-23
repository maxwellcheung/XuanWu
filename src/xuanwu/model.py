from collections.abc import Sequence
import torch
from torch import nn
from torch.nn import functional as F
from torch_cluster import nearest
from torch_scatter import scatter_add
from torchdrug import core,layers
from torchdrug.layers import functional
from torchdrug.core import Registry as R
from . import attention as layer, geometry
@R.register("models.XuanWuAtomGate")
class AtomGateEncoder(nn.Module, core.Configurable):

    def __init__(
        self,
        input_dim,
        hidden_dims,
        num_relation,
        esm_dim=0,
        esm_proj_dim=0,
        esm_proj_norm=True,
        edge_input_dim=None,
        num_angle_bin=None,
        short_cut=False,
        batch_norm=False,
        activation="relu",
        concat_hidden=False,
        readout="sum",
        use_attn=True,
        local_radius=12.0,
        mutation_boost=1.0,
        fusion_stage="atom_gate",
        gate_bias=-2.,
    ):
        super(AtomGateEncoder, self).__init__()
        if not isinstance(hidden_dims, Sequence):
            hidden_dims = [hidden_dims]
        self.esm_dim = int(esm_dim) if esm_dim else 0
        self.esm_proj_dim = int(esm_proj_dim) if esm_proj_dim else 0
        self.esm_proj_norm = bool(esm_proj_norm)
        self.base_dim = input_dim - self.esm_dim
        self.input_dim = self.base_dim
        if fusion_stage != "atom_gate":
            raise ValueError("This release implements the validated atom_gate checkpoint only")
        self.output_dim = sum(hidden_dims) if concat_hidden else hidden_dims[-1]
        self.dims = [self.input_dim] + list(hidden_dims)
        self.edge_dims = [edge_input_dim] + self.dims[:-1]
        self.num_relation = num_relation
        self.num_angle_bin = num_angle_bin
        self.short_cut = short_cut
        self.concat_hidden = concat_hidden
        self.batch_norm = batch_norm
        self.use_attn = use_attn
        self.local_radius = float(local_radius) if local_radius is not None else None
        self.mutation_boost = float(mutation_boost)


        self.residue_esm_projections = nn.ModuleList([nn.Linear(self.esm_dim, dim) for dim in hidden_dims])
        self.residue_gates = nn.ModuleList([nn.Linear(2*dim, dim) for dim in hidden_dims])
        for gate in self.residue_gates:
            nn.init.constant_(gate.bias, gate_bias)
        self.residue_fusion_norms = nn.ModuleList([nn.LayerNorm(dim) for dim in hidden_dims])
        self.layers = nn.ModuleList()
        for i in range(len(self.dims) - 1):
            self.layers.append(layers.GeometricRelationalGraphConv(self.dims[i], self.dims[i + 1], num_relation,
                                                                   None, batch_norm, activation))
        self.atom_position_gather = geometry.AtomPositionGather()
        if use_attn:
            self.attn_layers = nn.ModuleList()
            for i in range(len(self.dims) - 1):
                self.attn_layers.append(layer.DDGAttention(self.dims[i + 1], self.dims[i + 1]))
        if num_angle_bin:
            self.spatial_line_graph = layers.SpatialLineGraph(num_angle_bin)
            self.edge_layers = nn.ModuleList()
            for i in range(len(self.edge_dims) - 1):
                self.edge_layers.append(layers.GeometricRelationalGraphConv(
                    self.edge_dims[i], self.edge_dims[i + 1], num_angle_bin, None, batch_norm, activation))

        if batch_norm:
            self.batch_norm_layers = nn.ModuleList()
            for i in range(len(self.dims) - 1):
                self.batch_norm_layers.append(nn.BatchNorm1d(self.dims[i + 1]))

        if readout == "sum":
            self.readout = layers.SumReadout()
        elif readout == "mean":
            self.readout = layers.MeanReadout()
        else:
            raise ValueError("Unknown readout `%s`" % readout)

    def _local_residue_mask(self, residue_graph):
        if self.local_radius is None or self.local_radius <= 0:
            return None
        if not hasattr(residue_graph, "is_mutation"):
            return None
        mutation_mask = residue_graph.is_mutation.to(torch.bool)
        if mutation_mask.sum().item() == 0:
            return None
        if hasattr(residue_graph, "node2graph"):
            mut_graph = residue_graph.node2graph[mutation_mask]
            num_graph = getattr(residue_graph, "num_graph", None)
            if num_graph is None:
                num_graph = int(residue_graph.node2graph.max().item()) + 1
            counts = torch.bincount(mut_graph, minlength=num_graph)
            if (counts == 0).any():
                return None
        center_position = residue_graph.node_position[mutation_mask]
        mut2graph = residue_graph.node2graph[mutation_mask]
        center_indices = nearest(residue_graph.node_position, center_position,
                                 residue_graph.node2graph, mut2graph)
        dist2 = ((residue_graph.node_position - center_position[center_indices]) ** 2).sum(-1)
        return dist2 <= (self.local_radius ** 2)

    def fuse(self, hidden, esm, i):
        semantic = self.residue_esm_projections[i](esm)
        gate = torch.sigmoid(self.residue_gates[i](torch.cat([hidden, semantic], dim=-1)))
        return self.residue_fusion_norms[i](hidden + gate * semantic)

    def forward(self, graph, input, all_loss=None, metric=None):
        residue_graph, node_mask = self.atom_position_gather(graph)
        pos_CA, _ = functional.variadic_to_padded(residue_graph.node_position, residue_graph.num_nodes, value=0)
        pos_CB = torch.where(
            residue_graph.atom_pos_mask[:, residue_graph.atom_name2id["CB"], None].expand(-1, 3),
            residue_graph.atom_pos[:, residue_graph.atom_name2id["CB"]],
            residue_graph.atom_pos[:, residue_graph.atom_name2id["CA"]]
        )
        pos_CB, _ = functional.variadic_to_padded(pos_CB, residue_graph.num_nodes, value=0)
        frame, _ = functional.variadic_to_padded(residue_graph.frame, residue_graph.num_nodes, value=0)

        if self.num_angle_bin:
            line_graph = self.spatial_line_graph(graph)
            edge_input = line_graph.node_feature.float()

        hiddens = []
        raw_esm = input[:, self.base_dim:]
        layer_input = input[:, :self.base_dim]
        for i in range(len(self.layers)):
            hidden = self.layers[i](graph, layer_input)
            if self.short_cut and hidden.shape == layer_input.shape:
                hidden = hidden + layer_input
            if self.num_angle_bin:
                edge_hidden = self.edge_layers[i](line_graph, edge_input)
                node_out = graph.edge_list[:, 1] * self.num_relation + graph.edge_list[:, 2]
                update = scatter_add(edge_hidden * graph.edge_weight.unsqueeze(-1), node_out, dim=0,
                                     dim_size=graph.num_node * self.num_relation)
                update = update.view(graph.num_node, self.num_relation * edge_hidden.shape[1])
                update = self.layers[i].linear(update)
                update = self.layers[i].activation(update)
                hidden = hidden + update
                edge_input = edge_hidden
            if self.batch_norm:
                hidden = self.batch_norm_layers[i](hidden)

            hidden = self.fuse(hidden, raw_esm, i)
            if self.use_attn:
                x, mask = functional.variadic_to_padded(hidden[node_mask], residue_graph.num_nodes, value=0)
                residue_hidden = self.attn_layers[i](x, pos_CA, pos_CB, frame, mask.bool())
                residue_hidden = functional.padded_to_variadic(residue_hidden, residue_graph.num_nodes)
                hidden[node_mask] += residue_hidden

            hiddens.append(hidden)
            layer_input = hidden

        if self.concat_hidden:
            node_feature = torch.cat(hiddens, dim=-1)
        else:
            node_feature = hiddens[-1]

        local_mask = self._local_residue_mask(residue_graph)
        if local_mask is not None:
            residue_subgraph = residue_graph.subgraph(local_mask)
            features = node_feature[node_mask][local_mask]
            if self.mutation_boost != 1.0 and hasattr(residue_subgraph, "is_mutation"):
                boost_mask = residue_subgraph.is_mutation.to(features.dtype).unsqueeze(-1)
                features = features * (1.0 + boost_mask * (self.mutation_boost - 1.0))
            graph_feature = self.readout(residue_subgraph, features)
        else:
            graph_feature = self.readout(residue_graph, node_feature[node_mask])

        mutation_feature = None
        if hasattr(residue_graph, "is_mutation"):
            mut_mask = residue_graph.is_mutation.to(torch.bool)
            if mut_mask.sum().item() > 0:
                mutation_feature = self.readout(residue_graph.subgraph(mut_mask), node_feature[node_mask][mut_mask])
        if mutation_feature is None:
            mutation_feature = graph_feature

        return {
            "graph_feature": graph_feature,
            "node_feature": node_feature,
            "mutation_feature": mutation_feature,
            "residue_feature": node_feature[node_mask],
            "residue_graph": residue_graph,
            "local_mask": local_mask if local_mask is not None else residue_graph.is_mutation.to(torch.bool),
        }
