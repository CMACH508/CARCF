# According to SelfKG, use the entity name via Wikidata API for python.
import pickle
import random
import os.path as osp
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.utils.rnn as rnn
from torch_geometric.data import Data, InMemoryDataset
import torch.nn.functional as F

from torch_geometric.io import read_txt_array
from torch_geometric.utils import sort_edge_index

class DWY100K(InMemoryDataset):
    pairs = ['dbp_wd', 'dbp_yg']
    def __init__(self, root:str, pair:str,
                 transform: Optional[Callable]=None,
                 pre_transform: Optional[Callable]=None):
        assert pair in ['dbp_wd', 'dbp_yg']
        self.pair = pair
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, 'raw')

    @property
    def raw_file_names(self) -> List[str]:
        return ['dbp_wd', 'dbp_yg']

    @property
    def processed_file_names(self) -> str:
        return f'{self.pair}.pt'
    
    def process(self):
        embs1_path = osp.join(self.raw_dir, self.pair, "raw_LaBSE_emb_1.pkl")
        embs2_path = osp.join(self.raw_dir, self.pair, "raw_LaBSE_emb_2.pkl")
        g1_path = osp.join(self.raw_dir, self.pair, "triples_1")
        g2_path = osp.join(self.raw_dir, self.pair, "triples_2")

        x1, edge_index1, rel1, assoc1 = self.process_graph(embs1_path, g1_path)
        x2, edge_index2, rel2, assoc2 = self.process_graph(embs2_path, g2_path)

        gt_path = osp.join(self.raw_dir, self.pair, 'ref_ent_ids')
        gt_y = self.process_y(gt_path, assoc1, assoc2)

        data = Data(x1=x1, edge_index1=edge_index1, rel1=rel1, x2=x2, 
                    edge_index2=edge_index2, rel2=rel2, gt_y=gt_y)
        
        torch.save(self.collate([data]), self.processed_paths[0])

    def process_graph(self, embs_path: str, triple_path: str,):
        with open(osp.join(embs_path), 'rb') as f:
            x_dict = pickle.load(f)
            
        g1 = read_txt_array(triple_path, sep='\t', dtype=torch.long)
        subj, rel, obj = g1.t()

        idx = list(x_dict.keys())
        random.shuffle(idx)     
        assoc = torch.full((max(idx) + 1, ), -1, dtype=torch.long) 
        assoc[idx] = torch.arange(len(idx))

        subj, obj = assoc[subj], assoc[obj]
        edge_index = torch.stack([subj, obj], dim=0)

        edge_index, rel = sort_edge_index(edge_index=edge_index, edge_attr=rel)

        xs = [None for _ in range(len(idx))]
        for i in idx:
            xs[assoc[i]] = torch.tensor(x_dict[i])
        
        x = rnn.pad_sequence(xs, batch_first=True)
        x = x.sum(dim=1)
        x = F.normalize(x, p=2, dim=-1)
        return x, edge_index, rel, assoc

    def process_y(self, path: str, assoc1: Tensor, assoc2: Tensor) -> Tensor:
        row, col = read_txt_array(path, sep='\t', dtype=torch.long).t()
        return torch.stack([assoc1[row], assoc2[col]], dim=0)
    
class SumEmbedding(object):
    def __call__(self, data):
        # 把entity 的word embeddings 加起来，比如 James Bob 有俩个words, 把他们对应的embedding 加起来
        data.x1, data.x2 = data.x1.sum(dim=1), data.x2.sum(dim=1)
        return data

if __name__ == '__main__':
    path = osp.join('..', 'data', 'DWY100K')
    for pair in DWY100K.pairs:
        data = DWY100K(path, pair)[0]
        print(data.x1.shape, data.x1.dtype)
        
    