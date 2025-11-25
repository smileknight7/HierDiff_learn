import argparse
import copy
import os
import pickle
import sys
from collections import deque                   
from multiprocessing import Pool

import numpy as np
import rdkit
import rdkit.Chem as Chem
import rdkit.Chem.AllChem as AllChem
import torch
import torch.nn as nn
import tqdm

#搜索是正向：从 visited 向外扩（e[0]∈visited, e[1]∉visited）。
#保存是反向：边记成 [new, old]。
#层级再翻转：search_edges.reverse() 后，整体变回“从根往外”的层序。


sys.path.append(".")

from data_utils.mol_tree import *

class bfs_node(object):
    def __init__(self, idx, links):
        self.idx = idx
        self.links = links
        self.depth = None


def get_bfs_order(edges, n_nodes):
    edges = list(zip(*edges))
    bfs_links = [[] for _ in range(n_nodes)]
    for i in range(n_nodes):
        for link_parent, link_son in edges:
            if link_parent == i:
                bfs_links[i].append(link_son)
            elif link_son == i:
                bfs_links[i].append(link_parent)
    bfs_nodes = [bfs_node(idx, links) for idx, links in enumerate(bfs_links)]
    queue = deque([bfs_nodes[0]])
    visited = set([bfs_nodes[0].idx])
    bfs_nodes[0].depth = 0
    order1,order2 = [[],], [[],]
    bfs_order = [[0] ,]
    while len(queue) > 0:
        x = queue.popleft()
        for y in x.links:
            y = bfs_nodes[y]
            if y.idx not in visited:
                queue.append(y)
                visited.add(y.idx)
                y.depth = x.depth + 1
                if y.depth > len(order1) - 1:
                    order1.append([])
                    order2.append([])
                    bfs_order.append([])
                order1[y.depth].append( (x.idx, y.idx) )
                order2[y.depth].append( (y.idx, x.idx) )
                bfs_order[y.depth].append(y.idx)
    return bfs_order, order1

# 这个是BFS搜索的实现逻辑（这里应该做的是反向层级BFS）
# 应该是使用这个   这个是一个反向BFS层次边提取器，按照BFS拓展次序找到每一层的新边，最后将层次序进行翻转（用于从叶层回溯生成或搜索）
def get_bfs_order_new(edges, n_nodes, start):
    visited = set()
    visited.add(start)                  # last_ind 或 predict_idx
    search_edges = []                   # 这个保存的是每层的边（元素数量是层数）
    bfs_order = []
    while len(visited) < n_nodes:
        depth_edges = []
        depth_nodes = []
        cache = []
        for e in edges:                 # 这里的edges是当前图的edge_list
            if e[0] in visited and e[1] not in visited:             # 先尽可能的搜索visited节点中的邻居
                cache.append(e[1])
                depth_edges.append([e[1], e[0]])        # 注意保存的边是反方向的  --->   终点--->起点
                depth_nodes.append(e[1])                # [(2,1),(3,1)]
        for n in cache:                                 # 同一层不会出现链
            visited.add(n)
        bfs_order.append(depth_nodes)
        search_edges.append(depth_edges)
    search_edges.reverse()                              # 将路径进行反向排列，这样就又变成了从根部开始(其实这个我不是很理解了)
    return search_edges                                 # 这里只是将层数进行了翻转，每层内的边顺序没有变
            

#DFS递归实现
def get_dfs_order(graph, start, visited=None, result=None):#if priority graph(dic should be sorted)
    if visited is None:                         # start = 0
        visited = set()
    if result is None:                          # result = none
        result = {'order': [], 'path': []}
    result['order'].append((start, len(result['path'])))   # 记录访问顺序和路径长度,表示len(path)次访问时间达到了start节点
    visited.add(start)                                      # visited ---> {0}
    for next_ in graph[start]:                             # 假设graph = {0:[1], 1:[0,2], 2:[1]}   （这里这个for循环遇到枝叶的时候会展开）
        if next_ not in visited:
            visited.add(next_)                             # visited --->  {0,1}
            result['path'].append((start, next_))          # result['path'] ---> [(0,1)]
            get_dfs_order(graph, next_, visited, result)   # result['order'] ---> [(0,0),(1,1)]   深度优先表现在这里
            result['path'].append((next_, start))          # len(result['path']) 表示在当前访问节点时，DFS 已经走过的边数（相当于时间戳）。
    return result                                          # result['path'].append((next_, start)) 回溯过程调用
                                                           # 这里这种递归是先走到最深处，再回溯调用上边那句话
    

def tree_to_train_graph(tree, vocab, return_type='get_all'):
    vocab = vocab.vocab
    vocab_size = len(vocab)
    edges = tree.adj_matrix.nonzero()
    bfs_order, bfs_paths = get_bfs_order(edges, len(tree.nodes))

    for i in range(len(tree.nodes)):
        smiles_id = vocab.index(tree.nodes[i].smiles)
        tree.nodes[i].fp = np.append(tree.nodes[i].fp, np.array([smiles_id]))

    if return_type == 'get_all':
        full_graph = [copy.deepcopy(tree) for _ in range(len(bfs_order))]
        #get all graphs in auto-regressive order
        collect_train_graph = []

        for search_ind, jt in zip(bfs_order, full_graph):
            search_depth = bfs_order.index(search_ind)
            undiscovered = bfs_order[search_depth + 1:]

            for node_id in range(len(jt.nodes)):
                if node_id == search_ind:
                    search_fp = len(vocab)#vocab + predict-token + undiscover-token
                    jt.nodes[node_id].fp[-1] = search_fp
                elif node_id in undiscovered:
                    undiscover_fp = len(vocab) + 1#vocab + predict-token + undiscover-token
                    jt.nodes[node_id].fp[-1] = undiscover_fp
            decode_adj_matrix = np.zeros(tree.adj_matrix.shape)
            if search_depth > 0:
                for edge in bfs_paths[:search_depth]:
                    decode_adj_matrix[edge[0], edge[1]] = 1
            jt.decode_adj_matrix = decode_adj_matrix
            collect_train_graph.append(jt)
        return collect_train_graph
    else:
        #randomly sample a graph from all graphs
        random_sample_id = random.randint(0, len(bfs_order)-1)
        search_ind = bfs_order[random_sample_id]
        jt = copy.deepcopy(tree)
        search_depth = bfs_order.index(search_ind)
        undiscovered = bfs_order[search_depth + 1:]

        for node_id in range(len(jt.nodes)):
            if node_id == search_ind:
                search_fp = len(vocab)#vocab + predict-token + undiscover-token
                jt.nodes[node_id].fp[-1] = search_fp
            elif node_id in undiscovered:
                undiscover_fp = len(vocab) + 1#vocab + predict-token + undiscover-token
                jt.nodes[node_id].fp[-1] = undiscover_fp
        bfs_edges = []
        if search_depth > 0:
            bfs_edges = [[edge[0], edge[1]] for edge in bfs_paths[:search_depth]]
                
        jt.bfs_edges = np.array(bfs_edges)
        return jt