import enum
import os
import os.path as osp
import random
import pickle
import pandas as pd
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.utils.rnn as rnn
from torch_geometric.data import Data, InMemoryDataset

from torch_geometric.io import read_txt_array
from torch_geometric.utils import sort_edge_index

class DBP15K_LaBSE(InMemoryDataset):
    pairs = ['fr_en', 'ja_en', 'zh_en']
    def __init__(self, root:str, pair: str, 
                 transform: Optional[Callable] = None,
                 pre_transform: Optional[Callable] = None):
        assert pair in ['en_zh', 'en_fr', 'en_ja', 'zh_en', 'fr_en', 'ja_en']
        self.pair = pair
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
        
    
    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, 'raw')

    @property
    def raw_file_names(self) -> List[str]:
        return ['zh_en', 'fr_en', 'ja_en']
    
    @property
    def processed_file_names(self) -> str:
        return f'{self.pair}.pt'
    
    def process(self):
        g1_path = osp.join(self.raw_dir, self.pair, 'triples_1')
        x1_path = osp.join(self.raw_dir, self.pair, 'raw_LaBSE_emb_1.pkl')
        g2_path = osp.join(self.raw_dir, self.pair, 'triples_2')
        x2_path = osp.join(self.raw_dir, self.pair, 'raw_LaBSE_emb_2.pkl')
        
        x1, assoc1 = self.process_graph(g1_path, x1_path)
        x2, assoc2 = self.process_graph(g2_path, x2_path)

        gt_path = osp.join(self.raw_dir, self.pair, 'ref_ent_ids')
        gt_y = self.process_y(gt_path, assoc1, assoc2)
        
        data = Data(x1=x1, x2=x2, gt_y=gt_y)

        torch.save(self.collate([data]), self.processed_paths[0])

    def get_adj(self, valid_len):
        adj = torch.zeros(20, 20).bool()
        for i in range(0, valid_len):
            adj[i, i] = 1
            adj[0, i] = 1
            adj[i, 0] = 1
        return adj

    def process_graph(self, triple_path: str, entity_feature_path: str, ) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        :Params: triple_path, relationship triples encoded by ids in source (target) KG. can be considered as edge index.
        :Params: feature_path, translated entity name.
        :Params: word embeddings dicts.
        """
        id_entity, id_neighbors_dict, id_adj_tensor_dict = {}, {}, {}
        with open(entity_feature_path, 'rb') as f:
            id_entity = pickle.load(f)
        
        triples = pd.read_csv(triple_path, header=None, sep='\t')
        triples.columns = ['head', 'relation', 'tail']

        for index, row in triples.iterrows():
            # head-rel-tail, tail is a neighbor of head
            # print("int(row['head']): ", int(row['head']))
            head_str = id_entity[int(row['head'])][0]
            tail_str = id_entity[int(row['tail'])][0]
    
        
            if not int(row['head']) in id_neighbors_dict.keys():
                id_neighbors_dict[int(row['head'])] = [head_str]
            if not tail_str in id_neighbors_dict[int(row['head'])]:
                id_neighbors_dict[int(row['head'])].append(tail_str)
            
            if not int(row['tail']) in id_neighbors_dict.keys():
                id_neighbors_dict[int(row['tail'])] = [tail_str]
            if not head_str in id_neighbors_dict[int(row['tail'])]:
                id_neighbors_dict[int(row['tail'])].append(head_str)
            
        for k, v in id_neighbors_dict.items():
            if len(v) < 20:
                id_adj_tensor_dict[k] = self.get_adj(len(v))
                id_neighbors_dict[k] = v + [[0]*768] * (20 - len(v))
            else:
                id_adj_tensor_dict[k] = self.get_adj(20)
                id_neighbors_dict[k] = v[:20]
        
        idx = list(id_neighbors_dict.keys())
        random.shuffle(idx)

        assoc = torch.full((max(idx) + 1, ), -1, dtype=torch.long)
        assoc[idx] = torch.arange(len(idx))

        x_train = []
        x_train_adj = None
        for k in idx:
            if x_train_adj == None:
                x_train_adj = id_adj_tensor_dict[k].unsqueeze(0)
            else:
                x_train_adj = torch.cat((x_train_adj, id_adj_tensor_dict[k].unsqueeze(0)), dim=0)
            x_train.append(id_neighbors_dict[k])
        
        x_train = torch.cat((torch.Tensor(x_train), x_train_adj), dim=2)
        
        
        return x_train, assoc

    def process_y(self, path: str, assoc1: Tensor, assoc2: Tensor) -> Tensor:
        row, col = read_txt_array(path, sep='\t', dtype=torch.long).t()       
        return torch.stack([assoc1[row], assoc2[col]], dim=0)



if __name__ == '__main__':
    path = osp.join('..', 'data', 'DBP15K_LaBSE')
    for pair in DBP15K_LaBSE.pairs:
        data = DBP15K_LaBSE(path, pair)[0]
        print(data.x1.shape, data.edge_index1.shape, data.rel1.shape)
