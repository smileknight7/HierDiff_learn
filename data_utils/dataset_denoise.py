# 第二阶段--->粗粒度优化训练数据集构建  dataset


import os
import pickle
import random

import numpy as np
import rdkit
import rdkit.Chem as Chem
import rdkit.Chem.AllChem as AllChem
import torch
import torch.nn as nn
from rdkit.Chem import QED, AllChem, Descriptors, RDConfig, rdMolDescriptors

from data_utils.data_diffuse import get_bfs_order_new, get_dfs_order

"""
from models.edge_denoise import (adj_matrix_to_edges_dfs,
                                 adj_matrix_to_edges_flat,
                                 attach_to_adj_matrix, concat_edges,
                                 pad_adj_matrix, split_edges, split_nodes,
                                 strip_adj_matrix)
                                 """
from torch.utils import data
from torch.utils.data import DataLoader

from data_utils.mol_tree import MolTree, Vocab
# from data_utils.data_diffuse import tree_to_train_graph
from data_utils.MPNN_pattern import dfs_bidirection, tree_to_search_tree

# 基于树分解的分步搜索样本，用于训练再当前已探索的子图上预测下一个节点及其位置属性
# only consider the position of the tree node (without angle and torision)
class mol_Tree_pos(data.Dataset):
    def __init__(self, args, dataname, split=None, vocab=None, x_perturb=1.0):
                                                                
        self.dataname = dataname                                        # GEOM_drug      
        self.args = args
        if dataname == "crossdock":
            self.split = split
            self.datapath_list = os.listdir(args.data_dir)              # data/GEOM_drugs_trees_blur_correct_adj
            self.vocab = vocab
        elif dataname == "GEOM_drug":                                   # GEOM_drug
            with open(args.split, "rb") as f:                           # data/geom_denoise_split.pkl   
                split_ = pickle.load(f)         
            self.datapath_list = os.listdir(args.data_dir)
            self.datapath_list.sort()
            self.datapath_list = [self.datapath_list[ind] for ind in split_]
            self.vocab = vocab
            self.array_dict = pickle.load(open(args.array_dict, "rb"))  # dataset/atom_embed_dict.pkl
        elif dataname == "QM9":
            with open(args.split, "rb") as f:
                split_ = pickle.load(f)
            self.datapath_list = os.listdir(args.data_dir)
            self.datapath_list.sort()
            self.datapath_list = [self.datapath_list[ind] for ind in split_]
            self.vocab = vocab
            self.array_dict = pickle.load(open(args.array_dict, "rb"))  
        else:
            raise ValueError("dataname not supported")

        search_mode = args.search_mode
        self.search_mode = dfs_bidirection

        self.node_coarse_type = args.node_coarse_type                       # prop
        
        #self.perturb_dist = torch.distributions.normal.Normal(0, x_perturb)
    

    def __len__(self):
        if self.dataname == "crossdock":
            return len(self.split)
        elif self.dataname == "GEOM_drug" or self.dataname == "QM9":
            return len(self.datapath_list)

    def __getitem__(self, index):
        if self.dataname == "crossdock":
            datapath = self.datapath_list[self.split[index]]
        else:
            datapath = self.datapath_list[index]                            # GEOM_drug
        with open(os.path.join(self.args.data_dir, datapath), "rb") as f:
            tree = pickle.load(f)                                           # 这里这个tree是同一个ligand的不同构象（或这个可能是树分解）
        if isinstance(tree, list):
            random.shuffle(tree)
            tree = tree[0]
            context = Descriptors.MolLogP(tree.mol3D)           # 计算logP（这个是ligand层面的）
            for node in tree.nodes:
                if self.args.context_nf:#only suited for element bag feature
                    node.fp = np.concatenate(
                        [
                            np.array(self.vocab.fp_df.loc[node.smiles]),
                            np.array([context]),
                        ]
                    )
                else:
                    if self.node_coarse_type == 'prop':
                        fp_fix = np.array(self.vocab.fp_df.loc[node.smiles])
                        contribute_TPSA = rdMolDescriptors._CalcTPSAContribs(tree.mol3D)            # 计算每个原子对TPSA的贡献
                        contribute_ASA = rdMolDescriptors._CalcLabuteASAContribs(tree.mol3D)
                        tpsa = sum([contribute_TPSA[i] for i in node.clique])/10
                        asa = (sum([list(contribute_ASA[0])[i] for i in node.clique]) + contribute_ASA[1])/10           # ASA会输出一个ligand的整体信息
                        node.fp = np.concatenate((np.array([node.hbd]), fp_fix, np.array([tpsa]), np.array([asa])))
                    elif self.node_coarse_type == 'elem':                                           # 这里要想一下后面怎么处理团簇中不同hbd数量的问题
                        fp_fix = np.array(self.vocab.fp_df.loc[node.smiles])
                        node.fp = fp_fix
            
            
# 这里这种写法就是自回归的写法，有空还是要研究一下，
            tree = tree_to_search_tree(                     # 这个是不是这次新构建的数据呢？   
                tree,                                  # 经过这样构建新添加了 tree.undiscovered tree.search_ind tree.last_ind属性，并对矩阵的内容进行调整，未探明的节点矩阵信息置零
                self.search_mode,                           # dfs_bidirection
                self.vocab,
                self.args.int_feature_size
            )
        feature_tensor = []                                 # 注意这里处理完后返回三种张量
        pos_tensor = []
        array_tensor = []
        for node_id, node in enumerate(tree.nodes):
            feature_tensor.append(torch.tensor(node.fp))
            pos_tensor.append(torch.tensor(node.pos))
            if not self.args.full_softmax:          # True     full_softmax=False --->每个节点的特征被离散化成词典索引，比如 [45, 102, 308]  只预测下一个 token 的索引
                if self.args.context_nf:            # 0        full_softmax=True  --->模型直接输出对所有可能 fragment 的概率分布
                    array_tensor.append(
                        torch.tensor(check_array_in_list(node.fp[:-2], self.array_dict[0])) 
                    )                                                           # array_dict: dataset/atom_embed_dict.pkl
                else:
                    array_tensor.append(
                        torch.tensor(check_array_in_list(node.fp[:-1], self.array_dict[0]))  # 截取上下文和vocab特征到self.array_dict[0]的表中查找到对应特征的索引来返回
                    )
        feature_tensor = torch.stack(feature_tensor)
        pos_tensor = torch.stack(pos_tensor)
        if not self.args.full_softmax:                      # True
            array_tensor = torch.stack(array_tensor)
        label_smiles = tree.nodes[tree.search_ind].smiles               # 根据search_ind取出node的smiles
        label = self.vocab.get_index(label_smiles)                      # label是vocab的索引

        val_miss = set(
            list((tree.adj_matrix - tree.search_adj_matrix_org).sum(1).nonzero()[0])        # 未探索节点
        )
        discover = set(list(tree.search_adj_matrix_org.sum(1).nonzero()[0]))                # 已探索节点
        
        focal = list(val_miss.intersection(discover))       # 已发现节点中与未探明节点集合中存在边链接的节点
                                                            # （frontier nodes）边界节点，这个还是应该想想的
        return {
            "feat": feature_tensor,
            "position": pos_tensor,
            "adj_matrix": tree.adj_matrix,
            "search_adj_matrix_org": tree.search_adj_matrix_org,
            "search_adj_matrix": tree.search_adj_matrix,
            "label": label,
            "array": array_tensor,
            "focal": focal,
            "discover": discover,
            "undiscovered": tree.undiscovered,
            "predict_idx": tree.search_ind,
            "last_ind": tree.last_ind,

        }




# 将特征数据转为独热编码
def PadCollate_onehot(batch, args):
    max_len = max([x["feat"].shape[0] for x in batch])
    max_pos = max([x["position"].shape[0] for x in batch])
    batch_size = len(batch)
    # feat_tensor = torch.zeros([len(batch), max_len, args.int_feature_size + args.num_continutes_feature + 1 + args.vocab_size])#add node vel feature
    feat_tensor = torch.zeros(
        [
            len(batch),
            max_len,
            args.int_feature_size               # 5
            + args.num_continutes_feature       # 3
            + args.context_nf                   # 0   这里这个上下文信息理论上应该填什么呢？
            + 1
            + 1,
        ]
    )  # only use index for vocab feature
    feat_mask = torch.zeros(feat_tensor.shape).bool()                   # 这里对整个张量来进行后边应该会这样做  ---->  feat_mask[i, :n, :] = True 
    #size_tensor = torch.zeros([len(batch), max_len], dtype=torch.long)
    array_tensor = torch.zeros([len(batch), max_len], dtype=torch.long)
    pos_tensor = torch.zeros([len(batch), max_pos, 3])
    # pos_mask = torch.zeros(pos_tensor.shape)
    edge_search = []
    # edge_pad = torch.zeros([len(batch)*max_len, len(batch)*max_len])
    search_adj_matrix = torch.zeros(len(batch), max_len, max_len).bool()
    search_adj_matrix_org = torch.zeros(len(batch), max_len, max_len).bool()
    adj_matrix = torch.zeros(len(batch), max_len, max_len).bool()
    edge_mask = torch.zeros(
        len(batch), max_len, max_len
    ).bool()  # only use for fully connected graph
                        # node_nums_batch[0] = 4 总节点数
    predict_idx = []    # predict_idx[0] = 2  当前节点
    last_ind = []       # last_ind[0] = 1     上一个节点
    label = torch.zeros(len(batch), dtype=torch.long)
    focal = []
    focal_cand = []
    undiscovered = []

    for i, sample in enumerate(batch):
        feat_tensor[
            i,
            : sample["feat"].shape[0],
            : args.int_feature_size + args.num_continutes_feature,
        ] = sample["feat"][:, : args.int_feature_size + args.num_continutes_feature]
        
        
        feat_tensor[
            i,
            : sample["feat"].shape[0],
            args.int_feature_size + args.num_continutes_feature,            # 这边要注意一下，上面是切片，下面是索引（之前定义的是8+1+1）
        ] = torch.tensor(
            [int(ind in sample["discover"]) for ind in range(sample["feat"].shape[0])]  # 添加已探明节点索引
        )
        
        feat_tensor[
            i,
            : sample["feat"].shape[0],
            args.int_feature_size
            + args.num_continutes_feature
            + 1 : args.int_feature_size
            + args.num_continutes_feature
            + args.context_nf
            + 1,
        ] = sample["feat"][
            :,
            args.int_feature_size
            + args.num_continutes_feature : args.int_feature_size           # 添加上下文内容
            + args.num_continutes_feature
            + args.context_nf,
        ]

        feat_tensor[
            i,
            : sample["feat"].shape[0],
            args.int_feature_size + args.num_continutes_feature + args.context_nf + 1,  # 添加vocab索引
        ] = sample["feat"][:, -1]


        feat_mask[i, : sample["feat"].shape[0], :] = 1
        #size_tensor[i, :sample['size'].shape[0]] = sample['size']
        if sample['array'] != []:                                   # 此时这个就是空值
            array_tensor[i, : sample["array"].shape[0]] = sample["array"]

        pos_tensor[i, : sample["position"].shape[0], :] = sample["position"]
        search_adj_matrix_org[
            i, : sample["adj_matrix"].shape[0], : sample["adj_matrix"].shape[1]
        ] = torch.tensor(sample["search_adj_matrix_org"])
        search_adj_matrix[                                                          # 应该是把这个当作监督信号？添加了一个当前节点边
            i, : sample["adj_matrix"].shape[0], : sample["adj_matrix"].shape[1]
        ] = torch.tensor(sample["search_adj_matrix"])
        adj_matrix[                     
            i, : sample["adj_matrix"].shape[0], : sample["adj_matrix"].shape[1]
        ] = torch.tensor(sample["adj_matrix"])

        edge_mask[
            i, : sample["adj_matrix"].shape[0], : sample["adj_matrix"].shape[1]
        ] = 1 - torch.eye(sample["adj_matrix"].shape[0])                        # 掩蔽对角线屏蔽自环
        label[i] = sample["label"]                                                # 下一个节点的类型(vocab索引)   

        predict_idx.append(sample["predict_idx"])                           # tree.search_ind   这两个索引只应用于样本内（进行局部搜索）
        last_ind.append(sample["last_ind"])                                 # tree.last_ind
        
        
        focal_cand.extend([ind + i * max_len for ind in sample["discover"]])    # i * max_len全局索引偏移（max_len内部有padding掉的节点）
        focal.extend([ind + i * max_len for ind in sample["focal"]])
        
        undiscovered.append(sample["undiscovered"])         # 局部索引

    node_nums_batch = feat_mask[:, :, 0].sum(1)         # 这里的作用其实和这个是一样的x["feat"].shape[0] for x in batch
                                                            # 这里是找到batch中有效节点（非padding的节点）

# 构建候选边，可能要在这里打分/softmax    
    if search_adj_matrix_org.sum() > 0:                     
        edge_search_flat = []
        
        # [[[0,1],[1,2]], []]， [[[0,1],[1,2]], []]
        for i, adj_matrix_slice in enumerate(search_adj_matrix_org):            # 按照样本打开，取出已探明节点的边
            edge_search_flat.append(
                adj_matrix_to_edges_flat(
                    strip_adj_matrix(adj_matrix_slice, node_nums_batch[i])
                )
            )
        # batch拼接  [[[0,1],[1,2],[4,5],[5,6]],[]]
        edge_search_flat = concat_edges(edge_search_flat, max_len)  # only one layer
                                                                                  # 这里处理完 ---> [ [边的列表1], [边的列表2], ...]
        
        # 展开 ([0,1,1,2,4,5,5,6]) ([])
        edge_search_flat = [
            torch.tensor([item for sublist in edge_search_flat[0] for item in sublist]),   # 按照这里计算似乎一共只有两层，这个还是要想想
            torch.tensor([item for sublist in edge_search_flat[1] for item in sublist]),
        ]
    else:
        edge_search_flat = [torch.tensor([]), torch.tensor([])]


# 额，下面这里还是不太理解啊，其实上面那个遍历就不是很懂了 应该都是基于BFS邻接矩阵进行展开
# edge_search_origin ：以 last_ind 为终点，表示上一步生成结束时的搜索树边结构；
# edge_search_pad ：以 predict_idx 为终点，表示当前预测节点更新后的搜索树边结构。

    if search_adj_matrix_org.sum() > 0:
        edge_search_origin = []
        for i, adj_matrix_slice in enumerate(search_adj_matrix_org):
            strip_m = strip_adj_matrix(adj_matrix_slice, node_nums_batch[i])
            if predict_idx[i] >= 0:
                edge_search_origin.append(
                    adj_matrix_to_edges_bfs(strip_m, blur_feature=None, end=last_ind[i])
                )
            else:
                edge_search_origin.append([])

        edge_search_origin = concat_edges(edge_search_origin, max_len) # 做全局偏移（只要又max_len就够了）
    else:
        edge_search_origin = []

    if search_adj_matrix.sum() > 0:
        edge_search_pad = []
        for i, adj_matrix_slice in enumerate(search_adj_matrix):
            strip_m = strip_adj_matrix(adj_matrix_slice, node_nums_batch[i])
            if predict_idx[i] >= 0:
                edge_search_pad.append(
                    adj_matrix_to_edges_bfs(
                        strip_m, blur_feature=None, end=predict_idx[i]
                    )
                )
            else:
                edge_search_pad.append([])

        edge_search_pad = concat_edges(edge_search_pad, max_len)            # 做全局偏移
    else:
        edge_search_pad = []

    focal = [1 if f in focal else 0 for f in focal_cand]        # 布尔mask --->focal_cand中哪些是focal节点

    return {
        "node_feat": [feat_tensor, feat_mask],
        "node_array": array_tensor,
        "node_pos": pos_tensor,
        "focal": torch.tensor(focal),  # nodes that can be connected
        "focal_cand": focal_cand,
        "real_focal": [
            l + i * max_len for i, l in enumerate(last_ind) if l >= 0
        ],  # nodes that connected this time
        "edge_search_pad": edge_search_pad,  # ordered edges
        "edge_search_pad_orig": edge_search_origin,  # ordered edges [:-1]
        "edge_search_flat": edge_search_flat,  # ordered edges [:-1] flat
        "search_adj_matrix": search_adj_matrix_org,  # adj matrix from edges [:-1]
        "edge_mask": edge_mask,
        "predict_idx": predict_idx,
        "label": label,
        "undiscovered": undiscovered,
    }  #"perturb_x": torch.stack([sample["perturb"] for sample in batch])'node_size': size_tensor,


"""
def flat_add(edge_list, add_num):
    for layer in edge_list:
        for edge_id, _ in enumerate(layer):
            layer[edge_id] = (layer[edge_id][0] + add_num, layer[edge_id][1] + add_num)
    return edge_list
"""


def pad_adj_matrix(adj_matrix):
    # pad bs, n_nodes, n_nodes into bs*n_nodes, bs*n_nodes
    bs, n_nodes = adj_matrix.shape[:2]
    adj_matrix_pad = torch.zeros(bs * n_nodes, bs * n_nodes).to(adj_matrix.device)
    for i in range(bs):
        adj_matrix_pad[
            i * n_nodes : (i + 1) * n_nodes, i * n_nodes : (i + 1) * n_nodes
        ] = adj_matrix[i]
    return adj_matrix_pad


def strip_adj_matrix(adj_matrix_pad, n_nodes):
    # n_nodes = torch.sum(adj_matrix_pad, dim=0).nonzero().max() + 1
    return adj_matrix_pad[:n_nodes, :n_nodes]


def adj_matrix_to_edges_flat(adj_matrix):
    return adj_matrix.nonzero().T.tolist()


def adj_matrix_to_edges_dfs(adj_matrix, blur_feature, end, priority=False):
    # adj_matrix need to remove the padding first
    if adj_matrix.sum() == 0:
        return [[]]
    else:
        edges = np.array(adj_matrix.nonzero().cpu())
        val = np.sum(np.array(adj_matrix.cpu()), axis=-1)
        num_nodes = adj_matrix.shape[0]
        graph = [[] for i in range(num_nodes)]
        for edge in edges:
            if edge[1] not in graph[edge[0]]:
                graph[edge[0]].append(edge[1])
            if edge[0] not in graph[edge[1]]:
                graph[edge[1]].append(edge[0])
        dfs_result = get_dfs_order(graph, end)
        dfs_order, dfs_paths = dfs_result["order"], dfs_result["path"]
        dfs_depth = max([d[1] for d in dfs_order])
        dfs_paths_reverse = []
        for e in dfs_paths[:dfs_depth]:
            dfs_paths_reverse = [[e[1], e[0]]] + dfs_paths_reverse
        return dfs_paths_reverse


def adj_matrix_to_edges_bfs(adj_matrix, blur_feature, end, priority=False):
    # adj_matrix need to remove the padding first
    if adj_matrix.sum() == 0:
        return [[]]
    else:
        edges = np.array(adj_matrix.nonzero().cpu())
        # val = np.sum(np.array(adj_matrix.cpu()), axis=-1)
        node_count = set()
        for e0, e1 in edges:
            node_count.add(e0)
            node_count.add(e1)
        num_nodes = len(node_count)             # 找到节点总数
        bfs_result = get_bfs_order_new(edges, num_nodes, end)
        return bfs_result


def attach_to_adj_matrix(adj_matrix, edges):
    for e in edges:
        adj_matrix[e[0], e[1]] = 1
    return adj_matrix

# 做全局偏移，进行拼接
                                                            # len(e) = N_nodes - 1
def concat_edges(edges, n_nodes):             # edge_search_flat, max_len
    max_depth = max([len(e) for e in edges])                # 每个batch中edge长度不一样，这里是取batchs中最长的
    concat = [[] for _ in range(max_depth)]                 # 创建max_depth个空列表
    for i, e in enumerate(edges):                  # 1个e就是一张图中所有的edge表！！！e的数量应该就是node-1个，每个e内含一个子表
        e = flat_add(e, i * n_nodes)
        for l_i, l in enumerate(e):                # 应该是下面的layer，这里是把edge内的每一层边提取出来
            if len(l) > 0:
                if isinstance(l[0], int):
                    concat[l_i].append(l)
                else:
                    concat[l_i].extend(l)
            else:
                concat[l_i].extend(l)
    return concat

                                                       # Junction Tree VAE (JT-VAE)是每一个节点都包含一个邻接矩阵
def flat_add(edge_list, add_num):               # 由于e的每一个元素都要加，所以这里要额外写一个函数
    for layer in edge_list:                            # edge_list：[[(0,1),(1,2)],[(2,3)]]是这种的，表示一个样本的边结构
        for edge_id, _ in enumerate(layer):   # layer是：[(0,1),(1,2)]
            if isinstance(layer[edge_id], list):       # 注意上边写的有点不对，edge是用列表而不是元组构建的
                layer[edge_id] = (
                    layer[edge_id][0] + add_num,       # i * n_nodes 用这个数字做偏移，对每条边索引做偏移
                    layer[edge_id][1] + add_num,
                )
            else:
                layer[edge_id] += add_num
    return edge_list


def check_array_in_list(array, list_a):             # (node.fp[:-2], self.array_dict[0])
    for ind, ref in enumerate(list_a):                   # (node.fp[:-1], self.array_dict[0])
        if ((array - ref) ** 2).sum() == 0:
            return ind
    return None
