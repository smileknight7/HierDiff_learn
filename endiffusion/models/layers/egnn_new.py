import math

import torch
from torch import nn

# from zmq import device


#图卷积网络，节点特征和边特征更新
class GCL(nn.Module):
    def __init__(self, input_nf, output_nf, hidden_nf, normalization_factor, aggregation_method, # input,output和hidden都采用self.hidden_nf
                 edges_in_d=0, nodes_att_dim=0, act_fn="silu", attention=False):        # attention = True
        super(GCL, self).__init__()
        input_edge = input_nf * 2
        if act_fn == "silu":
            act_fn = nn.SiLU()
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method            # SUM
        self.attention = attention

        self.edge_mlp = nn.Sequential(                      
            nn.Linear(input_edge + edges_in_d, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn)

        self.node_mlp = nn.Sequential(
            nn.Linear(hidden_nf + input_nf + nodes_att_dim, hidden_nf),         
            act_fn,
            nn.Linear(hidden_nf, output_nf))

        if self.attention:                                  # node_model和edge_model的区别 ----->   这里计算了注意力权重
            self.att_mlp = nn.Sequential(
                nn.Linear(hidden_nf, 1),
                nn.Sigmoid())

    def edge_model(self, source, target, edge_attr, edge_mask):
        if edge_attr is None:  # Unused.
            out = torch.cat([source, target], dim=1)                
        else:
            out = torch.cat([source, target, edge_attr], dim=1)     # h[row], h[col]拼接这两个节点特征,和边特征
        mij = self.edge_mlp(out)

        if self.attention:
            att_val = self.att_mlp(mij)                             # 计算注意力权重（将之前融合了的节点特征变为一个值）
            out = mij * att_val
        else:
            out = mij

        if edge_mask is not None:
            out = out * edge_mask
        return out, mij

    def node_model(self, x, edge_index, edge_attr, node_attr):
        row, col = edge_index
        agg = unsorted_segment_sum(edge_attr, row, num_segments=x.size(0),
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)
        if node_attr is not None:
            agg = torch.cat([x, agg, node_attr], dim=1)
        else:
            agg = torch.cat([x, agg], dim=1)                # 应该是使用这个，没有节点特征吧，h就已经是节点特征了啊
        out = x + self.node_mlp(agg)
        return out, agg

    def forward(self, h, edge_index, edge_attr=None, node_attr=None, node_mask=None, edge_mask=None):
        row, col = edge_index
        edge_feat, mij = self.edge_model(h[row], h[col], edge_attr, edge_mask)      # out计算注意力后的结果 mij是没有乘注意力
        h, agg = self.node_model(h, edge_index, edge_feat, node_attr)               # 这里和x拼接完居然算是h的内容
        if node_mask is not None:
            h = h * node_mask
        return h, mij


class EquivariantUpdate(nn.Module):
    def __init__(self, hidden_nf, normalization_factor, aggregation_method,
                 edges_in_d=1, act_fn=nn.SiLU(), tanh=False, coords_range=10.0):
        super(EquivariantUpdate, self).__init__()
        self.tanh = tanh
        self.coords_range = coords_range
        input_edge = hidden_nf * 2 + edges_in_d
        layer = nn.Linear(hidden_nf, 1, bias=False)
        torch.nn.init.xavier_uniform_(layer.weight, gain=0.001)             # 初始化权重
        self.coord_mlp = nn.Sequential(                                     # 走了两层mlp
            nn.Linear(input_edge, hidden_nf),
            act_fn,
            nn.Linear(hidden_nf, hidden_nf),
            act_fn,
            layer)
        self.normalization_factor = normalization_factor
        self.aggregation_method = aggregation_method

    def coord_model(self, h, coord, edge_index, coord_diff, edge_attr, edge_mask):
        row, col = edge_index
        input_tensor = torch.cat([h[row], h[col], edge_attr], dim=1)        # 检查一下edge_attr是不是只有一个维度
        if self.tanh:
            trans = coord_diff * torch.tanh(self.coord_mlp(input_tensor)) * self.coords_range
        else:
            trans = coord_diff * self.coord_mlp(input_tensor)                       # 使用这个 coord_diff表示方向（这里是用节点特征和边特征计算的mlp作为偏移量）
        if edge_mask is not None:
            trans = trans * edge_mask
        agg = unsorted_segment_sum(trans, row, num_segments=coord.size(0),          # 这里是将node特征和edge特征做mlp构建偏移再聚合到pos上
                                   normalization_factor=self.normalization_factor,
                                   aggregation_method=self.aggregation_method)
        coord = coord + agg
        return coord

    def forward(self, h, coord, edge_index, coord_diff, edge_attr=None, node_mask=None, edge_mask=None):
        coord = self.coord_model(h, coord, edge_index, coord_diff, edge_attr, edge_mask)
        if node_mask is not None:
            coord = coord * node_mask
        return coord


#等变更新部分（先计算node和edge部分的多次更新，随后再计算pos的更新一次）
class EquivariantBlock(nn.Module):                      # 进行2次数GCL一次EquivariantUpdate
    def __init__(self, hidden_nf, edge_feat_nf=2, act_fn=nn.SiLU(), n_layers=2, attention=True,
                 norm_diff=True, tanh=False, coords_range=30, norm_constant=1, sin_embedding=None,
                 normalization_factor=100, aggregation_method='sum'):
        super(EquivariantBlock, self).__init__()
        self.hidden_nf = hidden_nf
        #self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range)             # EGNN中控制坐标更新的尺度范围
        self.norm_diff = norm_diff
        self.norm_constant = norm_constant                          # EGNN中控制坐标更新的数值稳定性
        self.sin_embedding = sin_embedding
        self.normalization_factor = normalization_factor            # 信号尺度和稳定性控制
        self.aggregation_method = aggregation_method                # sum

        for i in range(0, n_layers):                                # GCL是图卷积层   ---> 经过n_layers个GCL层在过一个等变更新
            self.add_module("gcl_%d" % i, GCL(self.hidden_nf, self.hidden_nf, self.hidden_nf, edges_in_d=edge_feat_nf,
                                              act_fn=act_fn, attention=attention,
                                              normalization_factor=self.normalization_factor,
                                              aggregation_method=self.aggregation_method))
        self.add_module("gcl_equiv", EquivariantUpdate(hidden_nf, edges_in_d=edge_feat_nf, act_fn=nn.SiLU(), tanh=tanh,
                                                       coords_range=self.coords_range_layer,
                                                       normalization_factor=self.normalization_factor,
                                                       aggregation_method=self.aggregation_method))
        
        
        #self.to(self.device)
# 这里是先从h ---> x 做了更新，后面又从h,x ---> x做了更新等变更新
    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None, edge_attr=None):
        # Edit Emiel: Remove velocity as input
        distances, coord_diff = coord2diff(x, edge_index, self.norm_constant)
        if self.sin_embedding is not None:
            distances = self.sin_embedding(distances)
        edge_attr = torch.cat([distances, edge_attr], dim=1)                # 这里是将距离和边特征拼接起来作为新的边特征
        for i in range(0, self.n_layers):
            h, _ = self._modules["gcl_%d" % i](h, edge_index, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
        x = self._modules["gcl_equiv"](h, x, edge_index, coord_diff, edge_attr, node_mask, edge_mask)

        # Important, the bias of the last linear might be non-zero
        if node_mask is not None:
            h = h * node_mask
        return h, x



# EGNN的主要结构是什么？
class EGNN(nn.Module):               # 更新3次
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, act_fn="silu", n_layers=3, attention=False,
                 norm_diff=True, out_node_nf=None, tanh=False, coords_range=30, norm_constant=1, inv_sublayers=2,
                 sin_embedding=False, normalization_factor=100, aggregation_method='sum'):
        super(EGNN, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        # self.device = device
        self.n_layers = n_layers
        self.coords_range_layer = float(coords_range/n_layers)              # 将整体坐标在模型的层数之间进行平均分配
        self.norm_diff = norm_diff                                          # True
        self.normalization_factor = normalization_factor                    # 100   归一化因子（控制数值尺度）
        self.aggregation_method = aggregation_method                        # sum

        if act_fn == "silu":
            act_fn = nn.SiLU()

        if sin_embedding:                                                   # False
            self.sin_embedding = SinusoidsEmbeddingNew()
            edge_feat_nf = self.sin_embedding.dim * 2
        else:
            self.sin_embedding = None
            edge_feat_nf = 2

        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)              # hidden_nf=64
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module("e_block_%d" % i, EquivariantBlock(hidden_nf, edge_feat_nf=edge_feat_nf,
                                                               act_fn=act_fn, n_layers=inv_sublayers,
                                                               attention=attention, norm_diff=norm_diff, tanh=tanh,
                                                               coords_range=self.coords_range_layer, norm_constant=norm_constant,
                                                               sin_embedding=self.sin_embedding,
                                                               normalization_factor=self.normalization_factor,
                                                               aggregation_method=self.aggregation_method))
        # self.to(self.device)

    def forward(self, h, x, edge_index, node_mask=None, edge_mask=None):
        # Edit Emiel: Remove velocity as input
        distances, _ = coord2diff(x, edge_index)           # 相对距离
        if self.sin_embedding is not None:                              # False
            distances = self.sin_embedding(distances)
        h = self.embedding(h)
        for i in range(0, self.n_layers):
            h, x = self._modules["e_block_%d" % i](h, x, edge_index, node_mask=node_mask, edge_mask=edge_mask, edge_attr=distances)

        # Important, the bias of the last linear might be non-zero
        h = self.embedding_out(h)
        if node_mask is not None:
            h = h * node_mask
        return h, x






# 这个没有用唉
class GNN(nn.Module):
    def __init__(self, in_node_nf, in_edge_nf, hidden_nf, aggregation_method='sum',
                 act_fn="silu", n_layers=4, attention=False,
                 normalization_factor=1, out_node_nf=None):
        super(GNN, self).__init__()
        if out_node_nf is None:
            out_node_nf = in_node_nf
        self.hidden_nf = hidden_nf
        # self.device = device
        self.n_layers = n_layers
        if act_fn == "silu":
            act_fn = nn.SiLU()
        ### Encoder
        self.embedding = nn.Linear(in_node_nf, self.hidden_nf)
        self.embedding_out = nn.Linear(self.hidden_nf, out_node_nf)
        for i in range(0, n_layers):
            self.add_module("gcl_%d" % i, GCL(
                self.hidden_nf, self.hidden_nf, self.hidden_nf,
                normalization_factor=normalization_factor,
                aggregation_method=aggregation_method,
                edges_in_d=in_edge_nf, act_fn=act_fn,
                attention=attention))
        
        # self.to(self.device)

    def forward(self, h, edges, edge_attr=None, node_mask=None, edge_mask=None):
        # Edit Emiel: Remove velocity as input
        h = self.embedding(h)
        for i in range(0, self.n_layers):
            h, _ = self._modules["gcl_%d" % i](h, edges, edge_attr=edge_attr, node_mask=node_mask, edge_mask=edge_mask)
        h = self.embedding_out(h)
        # Important, the bias of the last linear might be non-zero
        if node_mask is not None:
            h = h * node_mask
        return h


class SinusoidsEmbeddingNew(nn.Module):
    def __init__(self, max_res=30., min_res=30. / 2000., div_factor=4):
        super().__init__()
        self.n_frequencies = int(math.log(max_res / min_res, div_factor)) + 1
        #self.frequencies = 
        self.register_buffer("frequencies", 2 * math.pi * div_factor ** torch.arange(self.n_frequencies)/max_res)
        self.dim = len(self.frequencies) * 2

    def forward(self, x):
        x = torch.sqrt(x + 1e-8)
        emb = x * self.frequencies[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb.detach()


def coord2diff(x, edge_index, norm_constant=1):                 # 这里要看线团簇的边是怎么构建的
    row, col = edge_index
    coord_diff = x[row] - x[col]
    radial = torch.sum((coord_diff) ** 2, 1).unsqueeze(1)       # 计算每个坐标分量差值的平方和
    norm = torch.sqrt(radial + 1e-8)
    coord_diff = coord_diff/(norm + norm_constant)
    return radial, coord_diff                                   # coord_diff只是表示方向



# 计算每个节点参与边的特征叠加 ----->图节点聚合？
def unsorted_segment_sum(data, segment_ids, num_segments, normalization_factor, aggregation_method: str):
    """Custom PyTorch op to replicate TensorFlow's `unsorted_segment_sum`.
        Normalization: 'sum' or 'mean'.
    """
    result_shape = (num_segments, data.size(1))         # num_segments 是节点数  data --->edge_attr
    result = data.new_full(result_shape, 0)             # segment_ids 是 row
    import pdb

    # pdb.set_trace()  # Init empty result tensor.
    segment_ids = segment_ids.unsqueeze(-1).expand(-1, data.size(1))        # 对齐data，构建data的索引
    # print(data.device,segment_ids.device)
    result.scatter_add_(0, segment_ids, data)                               # 将edge特征聚合到对应的row节点
    if aggregation_method == 'sum':                     # sum
        result = result / normalization_factor

    if aggregation_method == 'mean':
        norm = data.new_zeros(result.shape)
        norm.scatter_add_(0, segment_ids, data.new_ones(data.shape))        # 这里是计算了一个每个节点可以形成多少条边的累加
        norm[norm == 0] = 1
        result = result / norm                          # norm的形式就还要除以每条边数
    return result
