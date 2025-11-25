#细粒度微调训练入口
import argparse
import logging
import os
import pickle
import time
from os.path import join

import numpy as np
import torch
import yaml
from easydict import EasyDict as edict
from yaml import Dumper, Loader

from data_utils.mol_tree import *

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from pytorch_lightning import LightningDataModule, LightningModule, Trainer
from pytorch_lightning.callbacks.early_stopping import EarlyStopping
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils import data
from torch.utils.data import DataLoader, random_split

import data_utils.dataset_denoise as dataset
from trainmodule.Edge_denoise import EdgeDenoise

parser = argparse.ArgumentParser()
parser.add_argument('--config_path',
                    type=str,
                    default='conf')

args = parser.parse_args()


cfg = edict({                                                           #这里采用的是硬编码的方式来确定不同脚本使用什么样的配置文件
    'dataset':
    yaml.load(open(join(args.config_path, 'dataset/denoise.yaml')),
            Loader=Loader),
    'model':
    yaml.load(open(join(args.config_path, 'model/edge_denoise.yaml')),
            Loader=Loader),
    'optim':
    yaml.load(open(join(args.config_path, 'optim/adamw.yaml')), Loader=Loader),
    'scheduler':
    yaml.load(open(join(args.config_path, 'scheduler/step_denoise.yaml')),
            Loader=Loader),
    'trainer':
    yaml.load(open(join(args.config_path, 'trainer/default.yaml')),
            Loader=Loader)
    })



#加载数据集部分
class GEOM_data_module(LightningDataModule):
    def __init__(self):
        super().__init__()
        with open(cfg.dataset.vocab_path, "r") as f:                # dataset/vocab.txt    啊这个也是有做词汇表的
            vocab = [x.strip() for x in f.readlines()]

        if cfg.dataset.node_coarse_type == 'prop':                  # prop 默认使用这个
            cfg.dataset.vocab_fp_path = cfg.dataset.vocab_fp_path_prop          # dataset/vocab_blur_fps_updated.csv
            cfg.dataset.dataset.int_feature_size = 5
            cfg.dataset.dataset.num_continutes_feature = 3
        elif cfg.dataset.node_coarse_type == 'elem':
            cfg.dataset.vocab_fp_path = cfg.dataset.vocab_fp_path_elem
            cfg.dataset.dataset.int_feature_size = 3
            cfg.dataset.dataset.num_continutes_feature = 0

        vocab = Vocab(vocab, fp_df=pd.read_csv(cfg.dataset.vocab_fp_path, index_col=0))
        whole_dataset = dataset.mol_Tree_pos(cfg.dataset.dataset, dataname='GEOM_drug', vocab=vocab)
        torch.manual_seed(2022)             # cfg.dataset = dataset/denoise.yaml    在导入数据前不能对数据有随机化操作
        train_size, valid_size = int(len(whole_dataset) * 0.8), int(len(whole_dataset) * 0.1)
        test_size = len(whole_dataset) - train_size - valid_size
        dataset_list = torch.utils.data.random_split(whole_dataset, [train_size, valid_size, test_size])
        self.dataloader_train = DataLoader(dataset_list[0], **cfg.dataset.dataloader, collate_fn=lambda batch: dataset.PadCollate_onehot(batch, cfg.dataset.dataset))
        self.dataloader_valid = DataLoader(dataset_list[1], **cfg.dataset.dataloader, collate_fn=lambda batch: dataset.PadCollate_onehot(batch, cfg.dataset.dataset))
        self.dataloader_test = DataLoader(dataset_list[2], **cfg.dataset.dataloader, collate_fn=lambda batch: dataset.PadCollate_onehot(batch, cfg.dataset.dataset))
    def train_dataloader(self):
        return self.dataloader_train
    def val_dataloader(self):
        return self.dataloader_valid



tb_logger = TensorBoardLogger(cfg.trainer.default_root_dir, name='debug')       # pl_log/refine
trainer = Trainer(**cfg.trainer, logger=tb_logger, callbacks=[EarlyStopping(monitor="valid_all_accuracy", mode="max")])
model = EdgeDenoise(cfg)                            #这里就是将模型用cfg进行实例化了

trainer.fit(model, GEOM_data_module())

    
