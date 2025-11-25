# dataloader组织脚本 ----> train.fit


import os
from typing import Any, Dict

import torch
from pytorch_lightning import LightningDataModule
from torch.utils import data
from torch.utils.data import DataLoader, random_split

from dataset.blur_utils import PadCollate, mol_Tree_pos
from dataset.mol_tree import *


class GEOM_data(LightningDataModule):
    def __init__(self, 
        name,
        args: Dict[str,Any]
        ):
        super().__init__()                      # 这个表里的内容是5个
        if args.node_coarse_type == 'prop':        # prop               # 这里使用的都是geom_blur.yaml中的配置了
            print("GEOM_data init args:", args)                         # 添加这行来查看参数            
            vocab_fp_path = args.vocab_fp_path_prop                     # dataset/vocab_blur_fps_updated.csv
            args.feature_size = 8
        elif args.node_coarse_type == 'elem':   # 这个表里的内容是3个
            vocab_fp_path = args.vocab_fp_path_elem             
            args.feature_size = 3               # 这个element表示采用C,N,O?数量进行表征
        self.cwd = '../../../../../../../'
        print("current dir:", os.getcwd())
        args.vocab_path = os.path.join(self.cwd, args.vocab_path)           # /HierDiff/dataset/vocab.txt
        vocab_fp_path = os.path.join(self.cwd, vocab_fp_path)               # /HierDiff/dataset/vocab_blur_fps_updated.csv

        with open(args.vocab_path, "r") as f:
            vocab = [x.strip() for x in f.readlines()]
        vocab = Vocab(vocab, fp_df=pd.read_csv(vocab_fp_path, index_col=0))
        whole_dataset = mol_Tree_pos(args = args, dataname=args.data_name, vocab=vocab, split="train")
        torch.manual_seed(2022)
        train_size, valid_size = int(len(whole_dataset) * 0.9), int(len(whole_dataset) * 0.1)    #int是向下取整，所以这里将余数作为test_size
        test_size = len(whole_dataset) - train_size - valid_size                
        dataset_list = torch.utils.data.random_split(whole_dataset, [train_size, valid_size, test_size])
        self.dataloader_train = DataLoader(dataset_list[0], **args.dataloader_config, collate_fn=lambda batch: PadCollate(batch, args))
        self.dataloader_valid = DataLoader(dataset_list[1], **args.dataloader_config, collate_fn=lambda batch: PadCollate(batch, args))
                                                            # dataloader_config = batch_size: 16, num_workers: 16, pin_memory: True
    def train_dataloader(self):               # lightning框架规定的字段
        return self.dataloader_train

    def val_dataloader(self):
        return self.dataloader_valid
