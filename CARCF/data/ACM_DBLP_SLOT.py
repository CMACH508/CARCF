import os
import os.path as osp
import random
import numpy as np
import pickle
from scipy.io import loadmat
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import Tensor
import torch.nn.utils.rnn as rnn
from torch_geometric.data import Data, InMemoryDataset

from torch_geometric.io import read_txt_array
from torch_geometric.utils import sort_edge_index

class ACM_DBLP(InMemoryDataset):
    def __init__(self, root:str, 
                 transform: Optional[Callable] = None,
                 pre_transform: Optional[Callable] = None):
        super().__init__(root, transform, pre_transform)
        self.data, self.slices = torch.load(self.processed_paths[0])
    
    @property
    def raw_dir(self) -> str:
        return osp.join(self.root, 'raw')

    @property
    def processed_file_names(self) -> str:
        return f'dblp.pt'
    
    def process(self):
        file = np.load(osp.join(self.raw_dir, 'ACM-DBLP_0.2.npz'))
        x1 = file['x1'].astype('float32')
        x2 = file['x2'].astype('float32')
        edge_index1 = file['edge_index1']
        edge_index2 = file['edge_index2']
        
        gt_y = torch.tensor(np.concatenate([file['pos_pairs'], file['test_pairs']],0).astype('int64')).T
        
        x1_dim = x1.shape[0]
        x2_dim = x2.shape[0]
        
        Aadj, Badj = np.zeros([x1_dim, x1_dim]), np.zeros([x2_dim, x2_dim])

        for u, v in zip(edge_index1[0], edge_index1[1]):
            Aadj[u][v] = 1
            Aadj[v][u] = 1

        for u, v in zip(edge_index2[0], edge_index2[1]):
            Badj[u][v] = 1
            Badj[v][u] = 1
        
        edge_index1 = np.stack(Aadj.nonzero(), axis=0)
        edge_index2 = np.stack(Badj.nonzero(), axis=0)
        
        x1 -= x1.mean(0)
        x2 -= x2.mean(0) 
        data = Data(x1=torch.from_numpy(x1).float(), edge_index1=torch.from_numpy(edge_index1),  
                    x2=torch.from_numpy(x2).float(), edge_index2=torch.from_numpy(edge_index2), gt_y=gt_y)
        torch.save(self.collate([data]), self.processed_paths[0])

if __name__ == '__main__':
    path = osp.join('..', 'data', 'ACM_DBLP')
    data = ACM_DBLP(path)[0]
    print(data.x1,data.edge_index1, data.x2, data.edge_index2)
        