import enum
import os
import os.path as osp
import random
import json
import pickle
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
from torch_geometric.data import Data, InMemoryDataset

from torch_geometric.io import read_txt_array
from torch_geometric.utils import sort_edge_index

class DBP15K(InMemoryDataset):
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
        return ['en_zh', 'en_fr', 'en_ja', 'zh_en', 'fr_en', 'ja_en']
    
    @property
    def processed_file_names(self) -> str:
        return f'{self.pair}.pt'
    
    def process(self):
        embs = {}
        with open(osp.join(self.raw_dir, 'sub.glove.300d'), 'r') as f:
            for _, line in enumerate(f):
                info = line.strip().split(' ')
                if len(info) > 300:
                    embs[info[0]] = torch.tensor([float(x) for x in info[1:]])
                
        g1_path = osp.join(self.raw_dir, self.pair, 'triples_1')
        g2_path = osp.join(self.raw_dir, self.pair, 'triples_2')
        x1_path = osp.join(self.raw_dir, self.pair, 'ent_ids_1')
        x2_path = osp.join(self.raw_dir, self.pair, 'ent_ids_2')
        x_path = osp.join(self.raw_dir, self.pair, 'dbp_'+self.pair+'.json')
        
        x1, edge_index1, rel1, assoc1 = self.process_graph(
            g1_path, x1_path, x_path, embs)
        x2, edge_index2, rel2, assoc2 = self.process_graph(
            g2_path, x2_path, x_path, embs)
        
        gt_path = osp.join(self.raw_dir, self.pair, 'ref_ent_ids')
        gt_y = self.process_y(gt_path, assoc1, assoc2)
        print(x1.shape)
        data = Data(x1=x1, edge_index1=edge_index1, rel1=rel1, x2=x2, 
                    edge_index2=edge_index2, rel2=rel2, gt_y=gt_y)

        torch.save(self.collate([data]), self.processed_paths[0])

    def process_graph(self, triple_path:str, entity_path: str, feature_path: str, embeddings: Dict[str, Tensor],) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
        g = read_txt_array(triple_path, sep='\t', dtype=torch.long)
        subj, rel, obj = g.t()

        with open(entity_path) as f:
            entities = f.readlines()
        entities = list(map(int, [line.strip().split("\t")[0] for line in entities]))
        
        random.shuffle(entities)
        assoc = torch.full((max(entities) + 1, ), -1, dtype=torch.long)
        assoc[entities] = torch.arange(len(entities))

        ent_names = json.load(open(feature_path, "r"))

        # generate the bigram dictionary. 
        # reference: SEU
        d = {}
        count = 0
        for _,name in ent_names:
            for word in name:
                word = word.lower()
                for idx in range(len(word)-1):
                    if word[idx:idx+2] not in d:
                        d[word[idx:idx+2]] = count
                        count += 1
        ent_vec = torch.zeros(len(ent_names), 300)
        char_vec = torch.zeros(len(ent_names), len(d))
        for i, name in ent_names:
            k = 0 
            for word in name:
                word = word.lower()
                if word in embeddings:
                    ent_vec[i] += embeddings[word]
                    k += 1
                for idx in range(len(word) - 1):
                    char_vec[i, d[word[idx:idx+2]]] += 1
            if k:
                ent_vec[i] /= k
            else:
                ent_vec[i] = torch.rand(300) - 0.5

            if torch.sum(char_vec[i]) == 0:
                char_vec[i] = torch.rand(len(d)) - 0.5
            
            ent_vec[i] = ent_vec[i]/ torch.linalg.norm(ent_vec[i])
            char_vec[i] = char_vec[i] / torch.linalg.norm(char_vec[i])

        hyper_vec = torch.cat((ent_vec, char_vec), dim=-1)
        x = hyper_vec[entities]

        subj, obj = assoc[subj], assoc[obj]
        edge_index = torch.stack([subj, obj], dim=0) # 2xn
        
        # build the relational adjacency matrix.
        
        dr = {}
        for r in rel.tolist():
            if r not in dr:
                dr[r] = 0
            dr[r] += 1

        rel_weight = torch.stack([torch.log(torch.tensor(len(rel)) / dr[r]) for r in rel.tolist()]) # m
        # 对角线 rel
        diag = torch.stack([torch.arange(len(entities)), torch.arange(len(entities))]) # 2xn
        rel_diag = torch.log(torch.tensor(len(rel)) / len(entities)).repeat(len(entities))
        edge_index = torch.cat([edge_index, diag], dim=1)
        
        rel = torch.cat([rel_weight, rel_diag], dim=0)

        edge_index, rel = sort_edge_index(edge_index=edge_index, edge_attr=rel)
        
        return x, edge_index, rel, assoc
    
    def process_y(self, path: str, assoc1: Tensor, assoc2: Tensor):
        row, col = read_txt_array(path, sep='\t', dtype=torch.long).t() 
        return torch.stack([assoc1[row], assoc2[col]], dim=0)
    
if __name__ == '__main__':
    path = osp.join('..', 'data', 'DBP15K_SEU_OPT')
    for pair in DBP15K.pairs:
        data = DBP15K(path, pair)[0]
        print(data.x1.shape, data.edge_index1.shape, data.rel1)
                