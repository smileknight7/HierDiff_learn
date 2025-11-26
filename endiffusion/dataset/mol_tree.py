# 粗粒度diffusion的data构建
import torch
import copy
import os
import pickle
import random
import sys
import time
from collections import Counter
import multiprocessing as mp


import logging
import numpy as np
import pandas as pd
import rdkit
import rdkit.Chem as Chem
import rdkit.Chem.AllChem as AllChem
import tqdm
import traceback
from biopandas.pdb import PandasPdb


# sys.path.append('/home/AI4Science/qiangb/data_from_brain++/molgen/3D_jtvae')
# from dataset.chem_utils import (decode_stereo, enum_assemble, get_clique_mol,
#                                   get_mol, get_smiles, set_atommap,
#                                   tree_decomp)
from .chem_utils import (decode_stereo, enum_assemble, get_clique_mol,
                            get_mol, get_smiles, set_atommap,
                                tree_decomp)



logger = logging.getLogger(__name__)                        # .getLogger(__name__) 有main函数的时候就不适合使用这个方法了
logger.setLevel(logging.INFO)

fh = logging.FileHandler('bad_ligand.log')
fh.setLevel(logging.INFO)

formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
fh.setFormatter(formatter)
logger.addHandler(fh)




def read_pdb(path, mol, raid=6.0):                                               # 新增蛋白质读入与口袋截取
    
    pdb_df = PandasPdb().read_pdb(path)
    # print(pdb_df.df.keys())   检查有哪些dataframe
    protein_coord = pdb_df.df['ATOM'][['x_coord', 'y_coord', 'z_coord']]
    atom_type = pdb_df.df['ATOM']['atom_name']
    residue_name = pdb_df.df['ATOM']['chain_id'] + pdb_df.df['ATOM']['residue_number'].astype(str)
    residue_type = pdb_df.df['ATOM']['residue_name']

    ligand_coord = np.array(mol.GetConformer().GetPositions())
    protein_coord = np.array(protein_coord)
    pocket_residue = set()
    for i in range(len(protein_coord)):
        for j in range(len(ligand_coord)):
            dist = np.linalg.norm(protein_coord[i] - ligand_coord[j])
            if dist <= raid:
                pocket_residue.add(residue_name[i]) 
    protein_atom_idx = [i for i, r in enumerate(residue_name) if r in pocket_residue]
    protein = {
        'atom_type': [atom_type[i] for i in protein_atom_idx],
        'residue_name': [residue_name[i] for i in protein_atom_idx],
        'residue_type': [residue_type[i] for i in protein_atom_idx],
        'coord': protein_coord[protein_atom_idx]
    }
    CA_idx = [i for i, atom in enumerate(protein['atom_type']) if atom == 'CA']
    protein_CA ={
        'residue_type': [protein['residue_type'][i] for i in CA_idx],
        'coord': [protein['coord'][i] for i in CA_idx],
        'ligand_name': path.split('/')[-1].split('.')[0],
        'pocket_name': path.split('/')[-2]
    }

    return protein_CA


def read_protein_mol(mol_path, protein_path, name, data_name):

    mol_suppl = Chem.SDMolSupplier(mol_path)   
    mol_list = [x for x in mol_suppl if x is not None] 
    if len(mol_list) == 0:                                                  
        logger.info(f"[EMPTY_MOL] {data_name} file={mol_path}")
        return None
    mol = mol_list[0]
    protein_data = read_pdb(protein_path, mol) 

    try:
        if name == 'train':
            
            jt = MolTree(mol, vocab=None)  
            return (jt, protein_data)
        else:
            jt = MolTree(mol, vocab=None)  
            return (jt, protein_data)
    
    except Exception as e:
        lig_id = os.path.basename(mol_path)
        bad_ligands.append(lig_id)
        logger.info(f"[BAD_LIGAND] {data_name} file={mol_path}")
        logger.info(f"Error: {repr(e)}")
        logger.info(traceback.format_exc())
        logger.info(traceback.format_exc())
        traceback.print_exc()
        return None



def get_slots(smiles):
    mol = Chem.MolFromSmiles(smiles)
    return [(atom.GetSymbol(), atom.GetFormalCharge(), atom.GetTotalNumHs()) for atom in mol.GetAtoms()]

class Vocab(object):

    def __init__(self, smiles_list, fp_df):
        self.vocab = smiles_list
        self.vmap = {x:i for i,x in enumerate(self.vocab)}

        self.slots = [get_slots(smiles) for smiles in self.vocab]
        self.fp_df = fp_df
        
    def get_index(self, smiles):                        # 构建分子树节点
        return self.vmap[smiles]

    def get_smiles(self, idx):                          # 模型生成smiles的时候
        return self.vocab[idx]
    
    def get_fp(self, smiles):
        return np.array(self.fp_df.loc[smiles])

    def get_slots(self, idx):                           # 拼接片段的时候
        return copy.deepcopy(self.slots[idx])

    def size(self):                                     # 训练或生成的时候
        return len(self.vocab)

class MolTreeNode(object):                                     # 这个类主要是给node添加属性的   node.pos是团簇平均坐标，node.fp是团簇的摩根指纹拼接了团簇的hbd特征

    def __init__(self, smiles, pos, clique=[], vocab=None, hbd=None):     #vocab = vocab hbd = 
        self.smiles = smiles
        self.mol = get_mol(self.smiles)                 # 这里是转成kaikule
        self.wid = None
        self.fp = None
        if vocab:
            if smiles not in vocab.vmap:
                raise ValueError(f"Fragment {smiles} not in vocab")
            
            self.fp = vocab.fp_df.loc[smiles]                                     # .loc[smiles]使用标签定位
            self.fp = np.append(np.array(hbd), self.fp)         # Morgan fingerprint (ECFP) 这里将smiles转为分子指纹的方式就是为了解决片段长度不一致的问题
            self.wid = vocab.get_index(smiles)                                    # 但是这里要注意的一个问题是直接将指纹特征和其他特征进行拼接可能会导致信息稀释的问题，要先将指纹信息进行降维

        self.clique = [x for x in clique] #copy
        self.neighbors = []
        self.pos = pos
        self.hbd = hbd
        
    def add_neighbor(self, nei_node):
        self.neighbors.append(nei_node)

    def recover(self, original_mol):                            # 用于重建
        clique = []
        clique.extend(self.clique)
        if not self.is_leaf:
            for cidx in self.clique:
                original_mol.GetAtomWithIdx(cidx).SetAtomMapNum(self.nid)

        for nei_node in self.neighbors:
            clique.extend(nei_node.clique)
            if nei_node.is_leaf: #Leaf node, no need to mark 
                continue
            for cidx in nei_node.clique:
                #allow singleton node override the atom mapping
                if cidx not in self.clique or len(nei_node.clique) == 1:
                    atom = original_mol.GetAtomWithIdx(cidx)
                    atom.SetAtomMapNum(nei_node.nid)

        clique = list(set(clique))
        label_mol = get_clique_mol(original_mol, clique)
        self.label = Chem.MolToSmiles(Chem.MolFromSmiles(get_smiles(label_mol)))
        self.label_mol = get_mol(self.label)

        for cidx in clique:
            original_mol.GetAtomWithIdx(cidx).SetAtomMapNum(0)

        return self.label
    
    def assemble(self):                                     #用于采样重建   
        neighbors = [nei for nei in self.neighbors if nei.mol.GetNumAtoms() > 1]
        neighbors = sorted(neighbors, key=lambda x:x.mol.GetNumAtoms(), reverse=True)
        singletons = [nei for nei in self.neighbors if nei.mol.GetNumAtoms() == 1]
        neighbors = singletons + neighbors

        cands = enum_assemble(self, neighbors)
        if len(cands) > 0:
            self.cands, self.cand_mols, _ = zip(*cands)
            #check vanity here
            self.cands = list(self.cands)
            self.cand_mols = list(self.cand_mols)
        else:
            self.cands = []
            self.cand_mols = []

class MolTree(object):                  #  (mol, vocab=vocab)

    def __init__(self, mol, nodes=None, edge_index=None, vocab=None):
        if mol:#use for data preprocess
            self.smiles = Chem.MolToSmiles(mol)
            self.mol3D = mol
            self.mol3D = Chem.RemoveHs(self.mol3D)
            Chem.Kekulize(self.mol3D)                                       # 直接将mol读为凯库乐式是不会改变原子索引的

            cliques, edges = tree_decomp(self.mol3D)                    # cliques 非换上成键原子   这个edge就已经是tree的edge了
            self.adj_matrix = np.zeros((len(cliques), len(cliques)))  # 这个存入的是目标原子和邻接原子的关系矩阵
            self.nodes = []
            root = 0
            
            for i,c in enumerate(cliques):
                Chem.AddHs(self.mol3D)
                mol3D_checkH = self.mol3D
                Chem.AddHs(mol3D_checkH)
                Hydro_start = ('O', 'N', 'S', 'P')                      # 与H形成键的原子
                node_hbd = 0
                for atom_idx in c:                                      # c是一个团簇，包含了成键原子的index    
                    atom = mol3D_checkH.GetAtomWithIdx(atom_idx)
                    if atom.GetSymbol() in Hydro_start:
                        node_hbd += atom.GetTotalNumHs()
                                                                        # JT-VAE这类分子树的分解方法
                cmol = get_clique_mol(self.mol3D, c)          # 将团簇cliques转成一个分子
                try:
                    node_pos = np.mean([self.mol3D.GetConformer().GetAtomPosition(x) for x in c], axis=0)
                except:
                    #print('Bad Conformer, init 0 position \r')
                    node_pos = np.zeros((1,3))
                try:
                    node = MolTreeNode(get_smiles(cmol), node_pos, c, vocab=vocab, hbd=node_hbd)  # 构建树节点属性
                except ValueError:
                    return None   # 跳过这个样本
                
                self.nodes.append(node)
                if min(c) == 0:                                                     # 找到原子索引中的0号原子---->作为根节点
                    root = i                                                        # 获取对应团簇索引

            for x,y in edges:                                                       # 之间构建的node的邻接关系
                self.nodes[x].add_neighbor(self.nodes[y])                           # 在x节点对应的neighbors属性中加上了y节点   -----> node0.neighbors.append(node1)
                self.nodes[y].add_neighbor(self.nodes[x])
                self.adj_matrix[x, y] = 1                       # 这个构建了一种mask用来表示哪些节点之间是有边的
                self.adj_matrix[y, x] = 1       # met bug before                    # 这里建立对象级的无向图是为了结构化生成，解码，树遍历
                                                                
            if root > 0:                                        # 将矩阵进行0 ---> root进行交换，矩阵中的位置同样要交换
                self.nodes[0],self.nodes[root] = self.nodes[root],self.nodes[0]
                self.adj_matrix[[0, root], :] = self.adj_matrix[[root, 0], :]
                self.adj_matrix[:, [0, root]] = self.adj_matrix[:, [root, 0]]



            for i,node in enumerate(self.nodes):       # 用于重建    构建的时候也会用看样子
                node.nid = i + 1
                if len(node.neighbors) > 1: #Leaf node mol is not marked   neighbors =1 说明是叶节点，neighbors >1说明是枝节点
                    set_atommap(node.mol, node.nid)             # 枝节点，采用新的编号方式nid
                node.is_leaf = (len(node.neighbors) == 1)       # 是否叶节点采用bool进行区分

# 这里针对tree对象构建的属性如下   tree.mol3D tree.nodes tree.adj_matrix
#                                    node.mol，node.clique，node.pos，node.hbd  后面这部分用在重建 node.neighbors/node.is_leaf，node.nid







        elif nodes is not None:#    use for reconstruction                  # 这里是用来进行分子重构的
            #self.nodes = [MolTreeNode(node[0], node[1], vocab=vocab) for node in nodes]
            self.nodes = nodes
            for i in range(len(self.nodes)):
                self.nodes[i].idx = i
            self.adj_matrix = np.zeros((len(nodes), len(nodes)))
            self.decode_adj_matrix = np.zeros((len(nodes), len(nodes)))
            if edge_index is not None:
                exist_edge = set()
                for ind in range(edge_index[0].shape[0]):
                    i, j = edge_index[0][ind], edge_index[1][ind]
                    self.adj_matrix[i, j] = 1
                    self.adj_matrix[j, i] = 1
                    if (i, j) not in exist_edge:
                        self.nodes[i].add_neighbor(self.nodes[j])
                        exist_edge.add((i, j))
                    if (j, i) not in exist_edge:
                        self.nodes[j].add_neighbor(self.nodes[i])
                        exist_edge.add((j, i))
            
        else:
            raise ValueError('Invalid input for MolTreeNodes')
    def add_node(self, node, link_index):                           # 这个函数好像是没有使用到（这里要想想是怎么进行采样的）
        for i in link_index:
            self.nodes[i].add_neighbor(node)
            node.add_neighbor(self.nodes[i])
        new_adj_matrix = np.zeros((len(self.nodes) + 1, len(self.nodes) + 1))
        new_adj_matrix[:self.adj_matrix.shape[0], :self.adj_matrix.shape[1]] = self.adj_matrix
        new_decode_adj_matrix = np.zeros((len(self.nodes) + 1, len(self.nodes) + 1))
        new_decode_adj_matrix[:self.adj_matrix.shape[0], :self.adj_matrix.shape[1]] = self.decode_adj_matrix
        for i in link_index:
            new_adj_matrix[-1, i] = 1
            new_adj_matrix[i, -1] = 1
            new_decode_adj_matrix[i, -1] = 1
        self.adj_matrix = new_adj_matrix
        self.decode_adj_matrix = new_decode_adj_matrix
        self.nodes.append(node)

    def size(self):
        return len(self.nodes)

    def recover(self):
        for node in self.nodes:
            node.recover(self.mol3D)

    def assemble(self):
        for node in self.nodes:
            node.assemble()


    




if __name__ == "__main__":
    import sys
    lg = rdkit.RDLogger.logger() 
    lg.setLevel(rdkit.RDLogger.CRITICAL)

    vocab_dir = '/home/smileknight/learn_models/HierDiff/dataset/vocab.txt'
    with open(vocab_dir, 'r') as f:
        vocab = [x.strip() for x in f.readlines()]
    vocab_fp = pd.read_csv('/home/smileknight/learn_models/HierDiff/endiffusion/dataset/vocab_blur_fps_updated.csv', index_col=0)
    vocab = Vocab(vocab, vocab_fp)              # vocab_fp是一个dataframe 行索引是smiles 每一行是一个片段的fingerprint
    data_name = sys.argv[1]
    
    
    if data_name == 'crossdock':
        crossdock_dir_sdf = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/crossdock_mols.sdf'
        suppl = Chem.SDMolSupplier(crossdock_dir_sdf)
        mol_list = [x for x in suppl if x is not None]
        output_dir = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/crossdock_blur_trees'
            #code used for save mol trees of crossdock dataset
        for i, mol in enumerate(tqdm.tqdm(mol_list)):
            tree_list = []
            try:#check vocab compat automatically
                jt = MolTree(mol, vocab=vocab)                                      # 这里是在进行预处理数据
                tree_list.append(jt)
            except:
                continue
            with open(os.path.join(output_dir, f'{i}_drug_trees.pkl'), 'wb') as f:
                    pickle.dump(tree_list, f)
        
        print(f'{len(tree_list)} trees saved')
    
    elif data_name == 'GEOM_drug':                        # GEOM_drug
        base_dir = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/GEOM/rdkit_folder/drugs/'
        output_dir = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/GEOM_drugs_trees_blur_correct_adj'
        pickled_path = [os.path.join(base_dir, d) for d in os.listdir(base_dir)]     # 这个序列化的文件保存的是什么内容呢？
        start_time = time.time()                                                     # 这个base_dir应该指向的是geom数据集的实际内容，本部包含了pkl文件（一个分子的多个构象信息）
        for i, p in enumerate(tqdm.tqdm(pickled_path)):                              # 使用嵌套字典进行保存
            tree_list = []
            with open(p, 'rb') as f:
                try:
                    file = pickle.load(f)
                    mols = [file['conformers'][i]['rd_mol'] for i in range(len(file['conformers']))]
                    random.shuffle(mols)
                    if len(mols) > 4:
                        mols = mols[:4]                                 # 只取4个构象
                except:
                    continue #some pickled files are corrupted
                for mol in mols:
                    try:
                        jt = MolTree(mol, vocab=vocab)
                        tree_list.append(jt)
                    except:
                        continue#some mols are corrupted
                    '''
                    find_incompat = False
                    for node in jt.nodes:
                        if node.smiles not in vocab.vocab:
                            find_incompat = True
                            break
                    if find_incompat:
                        continue
                    else:
                        for node in jt.nodes:
                            node.fp = vocab.get_fp(node.smiles)
                    '''
                    
            if len(tree_list) > 1:
                with open(os.path.join(output_dir, f'{i}_drug_trees.pkl'), 'wb') as f:
                    pickle.dump(tree_list, f)
    
    
    
    
    elif data_name == 'crossdock_test':
        crossdock_dir_sdf = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/crossdock_mols.pkl'
        with open(crossdock_dir_sdf, 'rb') as f:
            mol_dic = pickle.load(f)
        mol_dic_keys = list(mol_dic.keys())
        random.shuffle(mol_dic_keys)
        mol_dic_test = {k: mol_dic[k] for k in mol_dic_keys}
        output_dir = '/home/AI4Science/qiangb/data_from_brain++/sharefs/3D_jtvae/crossdock_blur_trees_test.pkl'
        #code used for save mol trees of crossdock dataset
        all_tree_dic = {}
        tree_count = 0
        for k in tqdm.tqdm(mol_dic_test.keys()):
            tree_list = []
            for mol in mol_dic_test[k]:
                try:#check vocab compat automatically
                    jt = MolTree(mol, vocab=vocab)
                    tree_list.append(jt)
                except:
                    continue
            if len(tree_list) > 0:
                all_tree_dic[k] = tree_list
                tree_count += len(tree_list)
        print(f'{tree_count} trees saved for {len(all_tree_dic.keys())} receptors')
        with open(output_dir, 'wb') as f:
            pickle.dump(all_tree_dic, f)

    elif data_name == 'PDBbind_cond':

        base_dir = ''
        pdbbind_split = base_dir + 'data/pdbbind_split_1.pt'
        pdbbind_data = base_dir
        split_paths = torch.load(pdbbind_split)
        num_workers = 6
        output_trees = {"train":[], "test":[]}
        bad_ligands = []
        if not num_workers:
            for name in split_paths.keys():
                for line in tqdm.tqdm(split_paths[name]):
                    mol_path = os.path.join(pdbbind_data, line[1])                              # 当时分割spilt的时候用字典更好感觉（这样描述不是很清晰）
                    protein_path = os.path.join(pdbbind_data, line[0])
                    filename = os.path.basename(line[1])
                    data_name = filename[:4]
                    
                    result = read_protein_mol(mol_path, protein_path, name, data_name=data_name)
                    if result is None:
                        continue

                    output_trees[name].append(result)

        else:

            pool =mp.Pool(num_workers)
            for name in split_paths.keys():
                batch_paths = []
                
                for line in tqdm.tqdm(split_paths[name]):
                    mol_path = os.path.join(pdbbind_data, line[1])
                    protein_path = os.path.join(pdbbind_data, line[0])
                    filename = os.path.basename(line[1])
                    data_name = filename[:4]

                    batch_paths.append((mol_path, protein_path, name, data_name))
                    if len(batch_paths) == num_workers:                     # 数据加载够了才会使用并行运算
                            results = pool.starmap(read_protein_mol, batch_paths)
                            for result in results:
                                if result is not None:
                                    output_trees[name].append(result)
                            batch_paths = []
                
                if len(batch_paths) > 0:
                    results = pool.starmap(read_protein_mol, iterable=batch_paths)
                    for result in results:
                        if result is not None:
                            output_trees[name].append(result)
            
        for i, d in tqdm.tqdm(enumerate(output_trees['train'])):
            with open( f'/home/smileknight/data/Hierdiff/train_{i}.pkl', mode='wb') as f:            # 这里做训练集的时候应该不需要找到对应的protein名字
                pickle.dump(d, f)
        
        for i, d in tqdm.tqdm(enumerate(output_trees['test'])):
            with open( f'/home/smileknight/data/Hierdiff/test_{i}.pkl', 'wb') as f:
                pickle.dump(d, file=f)
    
'''
    #count the distribution of numbers of tree nodes
    with open('/sharefs/sharefs-qb/3D_jtvae/crossdock_mols_trees.pkl', 'rb') as f:
        tree_list = pickle.load(f)
    num_list = [len(x.nodes) for x in tree_list]
    print(Counter(num_list))
    '''
