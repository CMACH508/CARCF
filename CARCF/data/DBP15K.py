import enum
import os
import os.path as osp
import json
import random
import numpy as np
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.utils.rnn as rnn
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
        return ['dbp_fr_en', 'dbp_ja_en', 'dbp_zh_en']
    
    @property
    def processed_file_names(self) -> str:
        return f'{self.pair}.pt'
    
    def process(self):
        embs = {}
        with open(osp.join(self.raw_dir, 'sub.glove.300d')) as f:
            for line in f.readlines():
                line = line.split()
                embs[line[0]] = np.array([float(x) for x in line[1:]])
        
        ent_name_dir = osp.join(self.raw_dir, 'dbp_'+self.pair)

        src_word_fea, tgt_word_fea, src_char_fea, tgt_char_fea, edge_index_src,  \
            edge_index_tgt, gt_y, src_rel_fea, tgt_rel_fea = self.process_graph(ent_name_dir, embs)

        data = Data(x1=src_word_fea, edge_index1=edge_index_src, rel1=src_rel_fea, 
                    x2=tgt_word_fea, edge_index2=edge_index_tgt, rel2=tgt_rel_fea, gt_y=gt_y)
        torch.save(self.collate([data]), self.processed_paths[0])

    def process_graph(self, ent_name_dir, embeddings):
        ent_name_path = osp.join(ent_name_dir, 'dbp_'+ self.pair+'.json')
        ent_names = json.load(open(ent_name_path, 'r'))
        
        #generate the bigram dictionary
        bigram_dict = {}
        count = 0
        for _,name in ent_names:
            for word in name:
                word = word.lower()
                for idx in range(len(word)-1):
                    if word[idx:idx+2] not in bigram_dict:
                        bigram_dict[word[idx:idx+2]] = count
                        count += 1

        word_vec_dict = np.zeros((len(ent_names),300))
        char_vec_dict = np.zeros((len(ent_names),len(bigram_dict)))

        for i, name in ent_names:
            k = 0
            for word in name:
                word = word.lower()
                if word in embeddings:
                    word_vec_dict[i] += embeddings[word]
                    k += 1
                for idx in range(len(word) -1):
                    char_vec_dict[i, bigram_dict[word[idx:idx+2]]] += 1
                # if k:
                #     word_vec_dict[i] /= k
                else:
                    word_vec_dict[i] += np.random.random(300)-0.5
                
                if np.sum(char_vec_dict[i]) == 0:
                    char_vec_dict[i] = np.random.random(len(bigram_dict))-0.5
                
                # word_vec_dict[i] = word_vec_dict[i]/ np.linalg.norm(word_vec_dict[i])
                # char_vec_dict[i] = char_vec_dict[i]/ np.linalg.norm(char_vec_dict[i])

        src_ents_path = osp.join(ent_name_dir, 'ent_ids_1')
        tgt_ents_path = osp.join(ent_name_dir, 'ent_ids_2')
        

        with open(src_ents_path, 'r') as f:
            src_ents = f.readlines()
        
        with open(tgt_ents_path, 'r') as f:
            tgt_ents = f.readlines()
        
        src_ents = np.array([line.strip().split("\t")[0] for line in src_ents]).astype(np.int64)    
        tgt_ents = np.array([line.strip().split("\t")[0] for line in tgt_ents]).astype(np.int64)
        
        np.random.shuffle(src_ents)
        np.random.shuffle(tgt_ents)
        assoc1 = torch.full((src_ents.max()+1, ), -1, dtype=torch.int64)
        assoc1[src_ents] = torch.arange(src_ents.size)
        
        assoc2 = torch.full((tgt_ents.max()+1, ), -1, dtype=torch.int64)
        assoc2[tgt_ents] = torch.arange(tgt_ents.size)

        src_triple_path = osp.join(ent_name_dir, 'triples_1')
        tgt_triple_path = osp.join(ent_name_dir, 'triples_2')

        triples1 = read_txt_array(src_triple_path, sep='\t', dtype=torch.long)
        src_head, src_rel, src_tail = triples1.t()
        src_sub,  src_obj = assoc1[src_head], assoc1[src_tail]
        edge_index_src = torch.stack([src_sub, src_obj], dim=0)

        triples2 = read_txt_array(tgt_triple_path, sep='\t', dtype=torch.long)
        tgt_head, tgt_rel, tgt_tail = triples2.t()
        tgt_sub,  tgt_obj = assoc2[tgt_head], assoc2[tgt_tail]
        edge_index_tgt = torch.stack([tgt_sub, tgt_obj], dim=0)

        # generate rel feature
        dr = {}
        for r in src_rel.numpy():
            if r not in dr:
                dr[r] = 0
            dr[r] += 1
        for r in tgt_rel.numpy():
            if r not in dr:
                dr[r] = 0
            dr[r] += 1
        
        src_rel_fea = []
        for rel in src_rel.numpy():
            src_rel_fea.append(torch.log((src_rel.shape[0] + tgt_rel.shape[0]) / torch.tensor(dr[rel])).long())
        src_rel_fea = torch.stack(src_rel_fea, dim=0)
        
        tgt_rel_fea = []
        for rel in tgt_rel.numpy():
            tgt_rel_fea.append(torch.log((src_rel.shape[0] + tgt_rel.shape[0]) / torch.tensor(dr[rel])).long())
        tgt_rel_fea = torch.stack(tgt_rel_fea, dim=0)
 
        
        src_word_features = [None for _ in range(len(src_ents))]
        src_char_features = [None for _ in range(len(src_ents))]
        tgt_word_features = [None for _ in range(len(tgt_ents))]
        tgt_char_features = [None for _ in range(len(tgt_ents))]
        for i in src_ents:
            src_word_features[assoc1[i]] = torch.from_numpy(word_vec_dict[i]).to(torch.float32)
            src_char_features[assoc1[i]] = torch.from_numpy(char_vec_dict[i]).to(torch.float32)
        src_word_fea = torch.stack(src_word_features, dim=0)
        src_char_fea = torch.stack(src_char_features, dim=0)
        
        for i in tgt_ents:
            tgt_word_features[assoc2[i]] = torch.from_numpy(word_vec_dict[i]).to(torch.float32)
            tgt_char_features[assoc2[i]] = torch.from_numpy(char_vec_dict[i]).to(torch.float32)
        tgt_word_fea = torch.stack(tgt_word_features, dim=0)
        tgt_char_fea = torch.stack(tgt_char_features, dim=0)
    
        # generate groud truth.
        gt_path = osp.join(ent_name_dir, 'ref_ent_ids')
        with open(gt_path, 'r') as f:
            aligned = f.readlines()
        
        aligned = np.array([line.replace("\n", "").split("\t") for line in aligned]).astype(np.int64)
        aligned_row = assoc1[aligned[:, 0]]
        aligned_col = assoc2[aligned[:, 1]]

        gt_y = torch.stack([aligned_row, aligned_col], dim=0)

        return src_word_fea, tgt_word_fea, src_char_fea, tgt_char_fea, edge_index_src, edge_index_tgt, gt_y, src_rel_fea, tgt_rel_fea
        
            

if __name__ == '__main__':
    path = osp.join('..', 'data', 'DBP15K')
    for pair in DBP15K.pairs:
        data = DBP15K(path, pair)[0]
        
            

    