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
import numpy as np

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
        gt_path = osp.join(self.raw_dir, self.pair, 'ref_ent_ids')
        # load triples
        # def reverse_triples(triples):
        #     reversed_triples = np.zeros_like(triples)
        #     for i in range(len(triples)):
        #         reversed_triples[i,0] = triples[i,2]
        #         reversed_triples[i,2] = triples[i,0]
                
        #         reversed_triples[i,1] = triples[i,1] + rel_size
                
        #     return reversed_triples

        # with open(g1_path) as f:
        #     triples1 = f.readlines()
            
        # with open(g2_path) as f:
        #     triples2 = f.readlines()
        
        # triples = np.array([line.replace("\n","").split("\t") for line in triples1 + triples2]).astype(np.int64)
        # node_size = max([np.max(triples[:,0]),np.max(triples[:,2])]) + 1
        # rel_size = np.max(triples[:,1]) + 1
        
        # all_triples = np.concatenate([triples,reverse_triples(triples)],axis=0)
        # all_triples = np.unique(all_triples,axis=0)

        # dr = {}
        # for x,r,y in all_triples:
        #     if r not in dr:
        #         dr[r] = 0
        #     dr[r] += 1
            
        # sparse_rel_matrix = []
        # for i in range(node_size):
        #     sparse_rel_matrix.append([i,i,np.log(len(all_triples)/node_size)]);
        # for h,r,t in all_triples:
        #     sparse_rel_matrix.append([h,t,np.log(len(all_triples)/dr[r])])

        # sparse_rel_matrix = np.array(sorted(sparse_rel_matrix,key=lambda x:x[0]))
        # print(sparse_rel_matrix[:,:2].shape, node_size, node_size)
        # sparse_rel_matrix = torch.sparse_coo_tensor(indices=sparse_rel_matrix[:,:2].T,values=sparse_rel_matrix[:,2],size=[node_size,node_size]).to_dense()
        # entity feature
        ent_names = json.load(open(x_path, "r"))

        # word_vecs = {}        
        # with open(osp.join(self.raw_dir, 'sub.glove.300d'), 'r') as f:
        #     for _, line in enumerate(f):
        #         info = line.strip().split(' ')
        #         if len(info) > 300:
        #             word_vecs[info[0]] = np.array([float(x) for x in info[1:]])

        # d = {}
        # count = 0
        # for _,name in ent_names:
        #     for word in name:
        #         word = word.lower()
        #         for idx in range(len(word)-1):
        #             if word[idx:idx+2] not in d:
        #                 d[word[idx:idx+2]] = count
        #                 count += 1

        # ent_vec = np.zeros((node_size,300))
        # char_vec = np.zeros((node_size,len(d)))
        # for i,name in ent_names:
        #     k = 0
        #     for word in name:
        #         word = word.lower()
        #         if word in word_vecs:
        #             ent_vec[i] += word_vecs[word]
        #             k += 1
        #         for idx in range(len(word)-1):
        #             char_vec[i,d[word[idx:idx+2]]] += 1
        #     if k:
        #         ent_vec[i]/=k
        #     else:
        #         ent_vec[i] = np.random.random(300)-0.5
                
        #     if np.sum(char_vec[i]) == 0:
        #         char_vec[i] = np.random.random(len(d))-0.5
        #     ent_vec[i] = ent_vec[i]/ np.linalg.norm(ent_vec[i])
        #     char_vec[i] = char_vec[i]/ np.linalg.norm(char_vec[i])
        
        # feature = np.concatenate([ent_vec,char_vec], -1)
        BERTfeature = np.load('/home/user/bi-ea/data/DBP15K_SEU_TRI/raw/dbp/LaBSE_{}.npy'.format(self.pair[:2]))
        feature = torch.tensor(BERTfeature)
        feature = feature / (feature.norm(dim=1)[:, None]+1e-16)
        node_size = feature.shape[0]
        file = np.load('/home/user/bi-ea/data/DBP15K_SEU_TRI/raw/dbp/KG{}.npz'.format(self.pair[:2]))
        sparse_rel_matrix = file['mat']
        sparse_rel_matrix = torch.sparse_coo_tensor(sparse_rel_matrix[:,:2].T, np.ones_like(sparse_rel_matrix[:,2]), (node_size,node_size)).float()
        

        # scr_entities and tgt_entities 
        with open(x1_path) as f:
            src_entities = f.readlines()
            
        with open(x2_path) as f:
            tgt_entities = f.readlines()
        
        src_entities = np.array([line.strip().split("\t")[0] for line in src_entities]).astype(np.int64)    
        tgt_entities = np.array([line.strip().split("\t")[0] for line in tgt_entities]).astype(np.int64)
        np.random.shuffle(src_entities)
        np.random.shuffle(tgt_entities)
        
        assoc1 = np.full((src_entities.max()+1, ), -1, dtype=np.int64)
        print(assoc1.shape, src_entities.shape, src_entities)
        assoc1[src_entities] = np.arange(src_entities.size)

        assoc2 = np.full((tgt_entities.max()+1, ), -1, dtype=np.int64)
        assoc2[tgt_entities] = np.arange(tgt_entities.size)

        with open(gt_path) as f:
            aligned = f.readlines()
        
        aligned = np.array([line.replace("\n", "").split("\t") for line in aligned]).astype(np.int64)
        aligned_row = torch.from_numpy(assoc1[aligned[:, 0]])
        aligned_col = torch.from_numpy(assoc2[aligned[:, 1]])
        gt_y = torch.stack([aligned_row, aligned_col], dim=0)
        
        # src and tgt features
        feature_src = feature[src_entities]
        feature_tgt = feature[tgt_entities]
        sparse_rel_matrix = sparse_rel_matrix.to_dense()
        adj_src = (sparse_rel_matrix[src_entities][:, src_entities]).to_sparse()
        adj_tgt = (sparse_rel_matrix[tgt_entities][:, tgt_entities]).to_sparse()
        print(adj_src, adj_src.shape)
        
        data = Data(x1=feature_src.float(), edge_index1=adj_src.coalesce().indices(), rel1=adj_src.coalesce().values().float(), 
                    x2=feature_tgt.float(), edge_index2=adj_tgt.coalesce().indices(), rel2=adj_tgt.coalesce().values().float(), gt_y=gt_y)

        torch.save(self.collate([data]), self.processed_paths[0]) 
    
if __name__ == '__main__':
    path = osp.join('..', 'data', 'DBP15K_SEU_TRI')
    for pair in DBP15K.pairs:
        data = DBP15K(path, pair)[0]
        print(data.x1.dtype, data.rel1.dtype, data.edge_index1.dtype, data.gt_y.dtype)
        
