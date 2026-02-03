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

class DOUBAN(InMemoryDataset):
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
        return f'douban.pt'
    
    def process(self):
        file = loadmat(osp.join(self.raw_dir, 'douban.mat'))
        x1 = file['online_node_label']
        x2 = file['offline_node_label']
        edge_index1 = file['online_edge_label'][0][1]
        edge_index2 = file['offline_edge_label'][0][1]
        gt_y = file['ground_truth'].T       # 2 x 1118
        edge_index1 = edge_index1.nonzero()
        edge_index2 = edge_index2.nonzero()
        
        x1 = np.array(x1.todense())
        x2 = np.array(x2.todense())
        gt_y = torch.tensor(np.array(gt_y, dtype=int)) - 1  # Original index start from 1
        
        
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
    path = osp.join('..', 'data', 'DOUBAN')
    data = DOUBAN(path)[0]
    print(data.x2.shape, data.edge_index2.shape, data.gt_y.dtype)
        