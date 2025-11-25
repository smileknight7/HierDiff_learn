# 这个脚本用于基于DFS的双向遍历，并且生成搜索树结构

import copy
import random
from functools import cmp_to_key

import numpy as np
import torch

from data_utils.data_diffuse import get_bfs_order, get_dfs_order


def forfor(a):
        return [item for sublist in a for item in sublist]
                                                                   # adj_matrix看一下这个矩阵是不是对称的说是（矩阵是否对称可以影响信息的流动方向）
#基于DFS的深度优先搜索，并且支持随机采样的双向遍历工具（主要用于在图结构中生成部分DFS搜索路径和为访问节点信息）
def dfs_bidirection(adj_matrix, blur_feature, sampling=None):
    edges = np.array(adj_matrix.nonzero()).T                # array([[0, 1, 2],                                （[0,1]
    val = np.sum(adj_matrix, axis=-1)                            #       [1, 2, 0]])   先返回这个样子的索引对，再转置成  [1,2]
    num_nodes = adj_matrix.shape[0]                                #                                                    [2,0])     
    graph = [[] for i in range(num_nodes)]                  # 构建空列表（存放该节点的邻居）---> 这个顺序和adj_matrix的索引顺序一致
    for edge in edges:
        if edge[1] not in graph[edge[0]]:                   # 这个应该是这样理解 adj_matrix 是由节点索引构成的，转为edges时变成了边索引-->随后又转为了边对，再从边对中取出了邻居节点
            graph[edge[0]].append(edge[1])
        if edge[0] not in graph[edge[1]]:
            graph[edge[1]].append(edge[0])                  # 构建目标节点的邻居列表
    dfs_result = get_dfs_order(graph, 0)
    dfs_order, dfs_paths = dfs_result['order'], dfs_result['path']   # ['order'] --->[(0,0),(1,1)] DFS访问节点和深度表(访问节点，访问次数)
    if sampling is not None:                      # sampling=None    # ['path']  ---> [(0,1),(1,0)] DFS访问路径(源节点，目标节点)
        random_sample_id = sampling
    else:
        random_sample_id = random.randint(0, len(dfs_order)-1)
        #random_sample_id = 7
    if random_sample_id == 0:
        return [[]], [i for i in range(adj_matrix.shape[0])], 0, -1
    search_ind = dfs_order[random_sample_id][0]
    search_depth = dfs_order[random_sample_id][1]
    dfs_depth = [d[1] for d in dfs_order]                           # 深度列表
    last_ind = dfs_order[dfs_depth.index(search_depth) - 1][0]      # 根据当前节点找到上一个节点
    undiscovered = [dfs_order[i][0] for i in range(len(dfs_order)) if dfs_order[i][1] > search_depth]  # 找到当前深度之后的所有节点
    if sampling:
        return [dfs_paths[:search_depth]], undiscovered, search_ind, dfs_order # 采样时输出所有节点和路径
    else:                                                           # 非采样时输出上个节点
        return [dfs_paths[:search_depth]], undiscovered, search_ind, last_ind
    
    
    # [dfs_paths[:search_depth]]已经走过的路径 
    # undiscovered 当前节点深度更深的所有节点
    # search_ind 当前节点
    # dfs_order 整个树的节点和访问顺序  ---> 采样时要输出
    # last_ind  上一个节点  ---> 非采样时要输出

#function that mask all the undiscovered nodes and mark the search node
def tree_to_search_tree(tree, search_method, vocab, noise_nf, add_noise=False):#search_method should be one of the functions above
    feature = torch.stack([torch.tensor(n.fp) for n in tree.nodes])     # 遍历当前这个tree内的元素
    #add noise for the int feature                              # search_method 就是上边的 dfs_bidirection(
    if add_noise:                                               # 应该是False
        noise = torch.rand_like(feature[:, :noise_nf]) - 0.5
        feature[:, :noise_nf] = feature[:, :noise_nf] + noise


    edges, undiscovered, search_ind, last_ind = search_method(tree.adj_matrix, feature)  # 这句还是挺关键的
    
    tree.search_edges = edges
    search_adj_matrix = np.array(tree.adj_matrix)        # 局部子图掩码 -----> 感觉这里有点像实现树状的自回归   这里是构建了自回归上下文掩码
    search_adj_matrix[undiscovered + [search_ind, ], :] = 0     # 拼接未选取节点和当前节点的索引，并按照索引将矩阵置零
    search_adj_matrix[:, undiscovered + [search_ind, ]] = 0
    
    
    tree.search_adj_matrix_org = copy.deepcopy(search_adj_matrix) # 未发现加目标节点是0的矩阵
    
    search_adj_matrix[last_ind, search_ind] = 1
    search_adj_matrix[search_ind, last_ind] = 1
    tree.search_adj_matrix = search_adj_matrix                      # 未发现是0，目标节点和上一个节点是1的矩阵


    for i, node in enumerate(iterable=tree.nodes):
        node.fp = feature[i]

    for n in tree.nodes:
        n.fp = np.append(n.fp, np.array(vocab.get_index(n.smiles)))  # 将n.fp和vocab索引拼接
    undiscovered_fp = vocab.size()
    search_fp = vocab.size()
    if len(undiscovered) > 0:
        for un in undiscovered:
            tree.nodes[un].fp[-1] = undiscovered_fp                 # 给正在探索的节点和未知节点打标记
    tree.nodes[search_ind].fp[-1] = undiscovered_fp

    if search_ind not in undiscovered:
        tree.undiscovered = undiscovered + [search_ind, ]
    else:
        tree.undiscovered = undiscovered
        
    tree.search_ind = search_ind
    tree.last_ind = last_ind
    
    return tree
