import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import to_dense_batch
from torch import Tensor
from torch.nn.parameter import Parameter

from GSSL.rel import RelCNN, RelCNN_MixUp, RelConv, RelConv_
from GSSL.gat import SelfKGEmbedder, GatCNN, EASolver
from GSSL.probability_layer import FullPro
from GSSL.affinity import Affinity

from torch_geometric.nn import GCNConv, GINConv, GATConv

from utils.hungarian import hungarian_sparse, hungarian
from utils.sinkhorn import Sinkhorn_sparse, Sinkhorn_topk_sparse,Sinkhorn_sparse_gumbel, Sinkhorn_sparse_top2, Sinkhorn_sparse_epsilon, Sinkhorn_sparse_rpcl

try: 
    from pykeops.torch import LazyTensor
except ImportError:
    LazyTensor = None

def to_dense(x, mask):
    out = x.new_zeros(tuple(mask.size()) + (x.size(-1), ))
    out[mask] = x
    return out

def to_sparse(x, mask):
    return x[mask]

def mask_gt(x, gt):
    ''' x: torch.tensor. [num_node * num_node] (dense)
        gt: torch.tensor. [2, num_gt] (sparse)
    '''
    mask = torch.zeros_like(x)
    mask.index_fill_(dim=1, index=gt[0], value=1)
    mask.index_fill_(dim=2, index=gt[1], value=1)
    mask = (torch.tensor(1.) - mask).bool()

    x_masked_gt = x.squeeze(0)[gt[0]].transpose(0, 1)
    x_masked_gt = x_masked_gt[gt[1]].transpose(0, 1)

    return x_masked_gt.unsqueeze(0), x[mask].view(-1, x.size(1)-gt.size(1), x.size(2)-gt.size(1)), mask


class matching(nn.Module):
    def __init__(self) -> None:
        super(matching, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3, batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.voting_layer = FullPro()
        self.hungarian = hungarian

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, train_y):
        
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        z_s, s_mask = to_dense_batch(z_s, batch_s, fill_value=0)
        z_t, t_mask = to_dense_batch(z_t, batch_t, fill_value=0)

        s_num_node = s_mask.sum(dim=-1)
        t_num_node = t_mask.sum(dim=-1)
        (batch_size, N_s, _), N_t = z_s.size(), z_t.size(1)

        assert z_s.size(0) == z_t.size(0), 'Encountered unequal batch-sizes'

        unary_affs = torch.matmul(z_s, z_t.transpose(-2, -1))

        probability = self.voting_layer(unary_affs, s_num_node, t_num_node)
        binary_m = self.hungarian(probability, s_num_node, t_num_node)

        return probability, binary_m

class matching_sparse_sinkhorn(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=300, num_layers=3,batch_norm=False,
                              cat=True, lin=True, dropout=0.5)
        # self.encoder = GatCNN(in_channels=768, out_channels=768, num_layers=1, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        # self.encoder = MyEmbedder(n_head=1, f_in=768, f_out=768, bias=True)

        self.affinity = Affinity(d=300)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)
        # self.sinkhorn = Sinkhorn_sparse_gumbel(max_iter=10)
        # self.sinkhorn = Sinkhorn_sparse_top2(max_iter=10)
        # self.hung = hungarian_sparse

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        # z_s = self.encoder(x_s)
        # z_t = self.encoder(x_t)
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)
        # unary_affs = torch.mm(z_s, z_t.transpose(0, 1))
        unary_affs = self.affinity(z_s, z_t)
        
        
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            s = self.softmax(unary_affs.T)
            s = s.T
            
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            s = self.softmax(unary_affs)
        
        probability = unary_affs
        _, binary_m, index_10 = self.sinkhorn(probability.detach())
        # binary_m = self.hung(probability)
        return _, probability, binary_m.to_dense(), binary_m, index_10


class matching_sparse_sinkhorn_modelparallel(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_modelparallel, self).__init__()
        # self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
        #                       cat=True, lin=True, dropout=0.5)
        self.encoder = GatCNN(in_channels=768, out_channels=768, num_layers=1, batch_norm=False, 
                              cat=True, lin=True, dropout=0.5).to('cuda:0')
        # self.encoder = SelfKGEmbedder(n_head=1, f_in=768, f_out=768, bias=True).to('cuda:0')
        self.easolver = EASolver().to('cuda:1')
        
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        # z_s = self.encoder(x_s.to('cuda:0'))
        # z_t = self.encoder(x_t.to('cuda:0'))
        z_s = self.encoder(x_s.to('cuda:0'), edge_index_s.to('cuda:0'))
        z_t = self.encoder(x_t.to('cuda:0'), edge_index_t.to('cuda:0'))

        probability, dense_binary_m, binary_m, index_10 = self.easolver(z_s.to('cuda:1'), z_t.to('cuda:1'))

        return probability, dense_binary_m, binary_m, index_10




class matching_topk_sinkhorn(nn.Module):
    def __init__(self) -> None:
        super(matching_topk_sinkhorn, self).__init__()
        self.encoder = RelCNN(in_channels=768, out_channels=128, num_layers=3,batch_norm=False,
                              cat=True, lin=True, dropout=0.5)
        # self.encoder = GatCNN(in_channels=768, out_channels=128, num_layers=2, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        # self.softmax = nn.Softmax(dim=-1)
        
        self.sinkhorn = Sinkhorn_topk_sparse(max_iter=10)
        # self.hung = hungarian_sparse
        self.backend = 'auto'
    def __topk__(self, x_s, x_t):
        device = x_s.device
        if LazyTensor is not None:
            h_s = x_s.unsqueeze(-2)
            h_t = x_t.unsqueeze(-3)
            h_s, h_t = LazyTensor(h_s), LazyTensor(h_t)
            unary_affs = (h_s * h_t).sum(dim=-1)
            
            if x_s.shape[1] >= x_t.shape[2]:
                # 全部的 nodes 用作产生 pseudo label.
                # normalization
                # unary_affs = unary_affs / LazyTensor(unary_affs.square().sum_reduction(dim=2).sqrt().unsqueeze(-1) - 1e-12).ifelse(unary_affs.square().sum_reduction(dim=2).sqrt().unsqueeze(-1), 1e-12)
                probability = unary_affs.exp() / unary_affs.exp().sum_reduction(dim=1)
                # 对于大规模的probability, 选择只保留(包含binary_m)的前topk 留作后面的loss 计算
                Kmax_index = (-unary_affs).argKmin(K=100, dim=1, backend=self.backend)
            else:
                Kmax_index = (-unary_affs).argKmin(K=100, dim=2, backend=self.backend)
                # TODO
            binary_m, index_10 = self.sinkhorn(probability, device)
            return Kmax_index, binary_m, index_10
        else:
            unary_affs = torch.mm(x_s, x_t.transpose(-2, -1))
            Kmax_index = unary_affs.topk(100, dim=2)[1]
            # TODO
            # print(unary_affs.shape, LazyTensor(unary_affs.square().sum_reduction(dim=2).sqrt().unsqueeze(-1) - 1e-12).shape)
            return Kmax_index
    
    def __include_pred_gt__(self, Kmax_index, binary_m, num_row, num_col, K=100):
        B, num_nodes, _ = Kmax_index.size()
        if num_row >= num_col:
            indice = binary_m._indices()[0]
        else:
            indice = binary_m._indices()[1]
        
        pred_mask_gt = (torch.eq(Kmax_index.squeeze(0), indice.unsqueeze(dim=1).expand(-1, K))).any(dim=-1)
        whole_mask_gt = torch.cat((torch.zeros((B,num_nodes,K-1), dtype=torch.bool, device=pred_mask_gt.device), (~pred_mask_gt).view(B ,-1, 1)), dim=2)
        
        return Kmax_index.masked_scatter_(whole_mask_gt, indice[~pred_mask_gt.squeeze(0)])
        
    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True):
        device = x_s.device
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        h_s, s_mask = to_dense_batch(z_s, batch_s, fill_value=0)
        h_t, t_mask = to_dense_batch(z_t, batch_t, fill_value=0)
        (B, N_s, C_out), N_t = h_s.size(), h_t.size(1)

        if x_s.shape[0] >= x_t.shape[0]:
            Kmax_index, binary_m, index_10 = self.__topk__(h_s, h_t) # Batchsize x N_t x K.
            Kmax_index = self.__include_pred_gt__(Kmax_index, binary_m, N_s, N_t)
            idx = Kmax_index.view(B, N_t * 100, 1).expand(-1, -1, C_out)
            tmp_s = torch.gather(h_s.view(B, N_s, C_out), -2, idx) # Batchsize X N_t *100 X C_out
            tmp_t = h_t.view(B, N_t, 1, C_out)
            tmp_unary_affs = (tmp_s.view(B, N_t, 100, C_out) * tmp_t).sum(dim=-1) # Batchsize X N_t *100
   
        else:
            Kmax_index, binary_m, index_10 = self.__topk__(h_s, h_t) # Batchsize x N_s x K.
            Kmax_index = self.__include_pred_gt__(Kmax_index, binary_m, N_s, N_t)
            tmp_s = h_s.view(B, N_s, 1, C_out)
            idx = Kmax_index.view(B, N_s * 100, 1).expand(-1, -1, C_out)
            tmp_t = torch.gather(h_t.view(B, N_t, C_out), -2, idx)
            tmp_unary_affs = (tmp_s * tmp_t.view(B, N_s, 100, C_out)).sum(dim=-1)

        # tmp_unary_affs = F.normalize(tmp_unary_affs, p=2, dim=-2)
        tmp_probability = tmp_unary_affs.softmax(dim=-1)        

        # # tmp_probability 还原为size = N_s, N_t 的矩阵, 稀疏表示
        # row = torch.arange(tmp_probability.size(1), device=device)
        # row = row.view(-1,1).repeat(1,100)
        # if x_s.shape[0] > x_t.shape[0]:
        #     idx = torch.stack([Kmax_index.view(-1), row.view(-1),], dim=0)
        # else:
        #     idx = torch.stack([row.view(-1), Kmax_index.view(-1)], dim=0)
        # size = torch.Size([N_s, N_t])
        # probability = torch.sparse_coo_tensor(idx, tmp_probability.view(-1), size, requires_grad=tmp_probability.requires_grad)
        # probability.__idx__ = Kmax_index
        # probability.__val__ = tmp_probability

        return Kmax_index, tmp_probability, binary_m, index_10
    
    def loss(self, Kmax_index, tmp_probability, binary_m, num_row, num_col, K=100):
        pred_ns = num_col if num_row >= num_col else num_row
        if num_row >= num_col:
            indice = binary_m._indices()[0]
        else:
            indice = binary_m._indices()[1]
        pos_sam = torch.sum(torch.log(tmp_probability[torch.eq(Kmax_index, indice.unsqueeze(dim=1).expand(-1, K))]))
        # neg_sam = torch.sum(torch.log(1-tmp_probability[~torch.eq(Kmax_index, indice.unsqueeze(dim=1).expand(-1, K))]))
    
        return - pos_sam / pred_ns

    # def loss(self, Kmax_pro, Kmax_index, binary_m, K=100):
    #     r"""
    #     Kmax_pro: the K max value of probability, if num_row > num_col, Batchsize x N_t x K.
    #     Kmax_index: the K max value indices of probability, if num_row > num_col, Batchsize x N_t x K.
    #     binary_m: pseudo label, Sparse Tensor with size N_s x N_t.
    #     """
    #     Kmax_pro, Kmax_index = Kmax_pro.squeeze(0), Kmax_index.squeeze(0) # N_t x K.
    #     indice_row = binary_m._indices()[0]
    #     pos_sam = torch.mean(torch.log(Kmax_pro[torch.eq(Kmax_index, indice_row.unsqueeze(dim=1).expand(-1, K))]))
    #     neg_sam = torch.mean(torch.log(Kmax_pro[~torch.eq(Kmax_index, indice_row.unsqueeze(dim=1).expand(-1, K))]))
    #     return -(pos_sam + neg_sam)


class matching_consistency(nn.Module):
    '''
    test the hungarian algorithm as pseudo label.
    '''
    def __init__(self):
        super(matching_consistency, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=2,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.voting_layer = FullPro()
        self.hungarian = hungarian
    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, train_y):
        
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        z_s, s_mask = to_dense_batch(z_s, batch_s, fill_value=0)
        z_t, t_mask = to_dense_batch(z_t, batch_t, fill_value=0)

        s_num_node = s_mask.sum(dim=-1)
        t_num_node = t_mask.sum(dim=-1)
        (batch_size, N_s, _), N_t = z_s.size(), z_t.size(1)

        assert z_s.size(0) == z_t.size(0), 'Encountered unequal batch-sizes'

        unary_affs = torch.matmul(z_s, z_t.transpose(-2, -1))
        probability = self.voting_layer(unary_affs, s_num_node, t_num_node)
        binary_m = self.hungarian(probability, s_num_node, t_num_node)
        # # 把有标签的部分 mask 掉
        # gt_probability, masked_probability, p_mask = mask_gt(probability, train_y)
        # masked_binary_m =self.hungarian(masked_probability, s_num_node - train_y.size(1), t_num_node - train_y.size(1))
        
        # 有标签的ground truth 和 无标签预测的标签联合产生 新标签矩阵
        
        # return gt_probability, masked_probability, probability, masked_binary_m, binary_m

        # pseudo data.
        ori_z_s = to_dense(x_s, s_mask)
        ori_z_t = to_dense(x_t, t_mask)
        
        cross_z_s = to_sparse(torch.bmm(binary_m, ori_z_t), s_mask)
        cross_z_t = to_sparse(torch.bmm(binary_m.transpose(1, 2), ori_z_s), t_mask)

        cross_z_s = self.encoder(cross_z_s, edge_index_s, edge_attr_s)
        cross_z_t = self.encoder(cross_z_t, edge_index_t, edge_attr_t)

        cross_z_s, cross_z_t = to_dense(cross_z_s, s_mask), to_dense(cross_z_t, t_mask)

        cross_unary_affs = torch.matmul(cross_z_s, cross_z_t.transpose(-2, -1))
        cross_probability = self.voting_layer(cross_unary_affs, s_num_node, t_num_node)
            
        return probability, binary_m, cross_probability

class matching_sparse_sinkhorn_consistency(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_consistency, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
                              cat=True, lin=True, dropout=0.5)
        # self.encoder = GatCNN(in_channels=768, out_channels=128, num_layers=2, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)
        # self.hung = hungarian_sparse

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True):
        
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)
        unary_affs = self.affinity(z_s, z_t)
        
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            probability = self.softmax(unary_affs.T)
            probability = probability.T
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            probability = self.softmax(unary_affs)
        
        binary_m, index_10 = self.sinkhorn(probability)

        # pseudo data.
        pseudo_x_s = torch.sparse.mm(binary_m, x_t)
        pseudo_x_t = torch.sparse.mm(binary_m.t(), x_s)
        pseudo_z_s = self.encoder(pseudo_x_s, edge_index_s, edge_attr_s)
        pseudo_z_t = self.encoder(pseudo_x_t, edge_index_t, edge_attr_t)
        # pseudo_unary_affs = torch.mm(pseudo_z_s, pseudo_z_t.transpose(0, 1))
        pseudo_unary_affs = self.affinity(pseudo_z_s, pseudo_z_t)
        # if pseudo_x_s.shape[0] > pseudo_x_t.shape[0]:
        #     pseudo_unary_affs = F.normalize(pseudo_unary_affs, p=2, dim=-1)
        #     pseudo_probability = self.softmax(pseudo_unary_affs.T)
        #     pseudo_probability = pseudo_probability.T
        # else:
        #     pseudo_unary_affs = F.normalize(pseudo_unary_affs, p=2, dim=-2)
        #     pseudo_probability = self.softmax(pseudo_unary_affs)

        return probability, binary_m.to_dense(), binary_m, index_10, unary_affs, pseudo_unary_affs

class matching_mixup(nn.Module):
    '''
    use mixup as data augmentation.
    loss: ConsistencyLoss(F_theta(Mix_lamda(u_i, u_j)), Mix_lamda(F_theta'(u_i), F_theta'(u_j)))
    theta' is an moving average of theta.
    '''
    def __init__(self):
        super(matching_mixup, self).__init__()
        self.encoder = RelCNN_MixUp(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.voting_layer = FullPro()
        self.hungarian = hungarian


    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s, 
                      x_t, edge_index_t, edge_attr_t, batch_t, train_y, lam=None):
        
        z_s, z_t, _, _ = self.encoder(x_s, edge_index_s, x_t, edge_index_t)
        z_s, s_mask = to_dense_batch(z_s, batch_s, fill_value=0)
        z_t, t_mask = to_dense_batch(z_t, batch_t, fill_value=0)
        
        s_num_node = s_mask.sum(dim=-1)
        t_num_node = t_mask.sum(dim=-1)

        assert z_s.size(0) == z_t.size(0), 'Encountered unequal batch-sizes'

        unary_affs = torch.matmul(z_s, z_t.transpose(-2, -1))
        probability = self.voting_layer(unary_affs, s_num_node, t_num_node)
        binary_m = self.hungarian(probability, s_num_node, t_num_node)

        # mix up
        z_s, z_t, z_mixed_s, z_mixed_t = self.encoder(x_s, edge_index_s, x_t, edge_index_t, mixup=True, binary_m=binary_m, lam=lam)
        
        
        return z_s, z_t, z_mixed_s, z_mixed_t, probability, binary_m

class matching_mixup_ori(nn.Module):
    '''
    input mixup, mixup both nodes and edge features.
    '''
    def __init__(self):
        super(matching_mixup_ori, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.voting_layer = nn.Softmax(dim=-1)
        self.hungarian = hungarian_sparse

        self.project = nn.Sequential(
            nn.Linear(in_features=256, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=256)
        )
    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s, 
                      x_t, edge_index_t, edge_attr_t, batch_t, lam=None):

        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        # 尝试一下稀疏矩阵相乘
        unary_affs = torch.mm(z_s, z_t.transpose(0, 1))
        # probability = F.normalize(unary_affs, p=2, dim=-1)
        probability = self.voting_layer(unary_affs)
        binary_m = self.hungarian(probability)

        # mixup both nodes and edges.
        to_be_mixed_z_t = torch.sparse.mm(binary_m, x_t)
        edge_s = torch.sparse_coo_tensor(indices=edge_index_s, values=torch.ones(edge_index_s.shape[1]), size=(len(x_s), len(x_s)), device=edge_index_s.device)
        edge_t = torch.sparse_coo_tensor(indices=edge_index_t, values=torch.ones(edge_index_t.shape[1]), size=(len(x_t), len(x_t)), device=edge_index_t.device)
        
        to_be_mixed_edge_t = torch.sparse.mm(binary_m, edge_t)
        to_be_mixed_edge_t = torch.sparse.mm(to_be_mixed_edge_t, binary_m.transpose(0, 1))
        
        assert x_s.shape[0] == to_be_mixed_z_t.shape[0], print(x_s.shape, to_be_mixed_z_t.shape, binary_m.shape, x_t.shape)
        x_mixed = x_s * lam + to_be_mixed_z_t * (1 - lam)
        
        edge_mixed = edge_s * lam + to_be_mixed_edge_t * (1 - lam)
        edge_index_mixed = edge_mixed._indices()
        z_mixed = self.encoder(x_mixed, edge_index_mixed)
        
        project_s, project_t, project_mixed = self.project(z_s), self.project(z_t), self.project(z_mixed)
        project_t = torch.sparse.mm(binary_m, project_t)
        return  project_s, project_t, project_mixed, probability, binary_m.to_dense()

class matching_mixup_ori_sinkhorn(nn.Module):
    '''
    input mixup, mixup both nodes and edge features.
    '''
    def __init__(self):
        super(matching_mixup_ori_sinkhorn, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)

    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s, 
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True, lam=None):

        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        # 尝试一下稀疏矩阵相乘
        unary_affs = torch.mm(z_s, z_t.transpose(0, 1))
        
        if x_s.shape[0] > x_t.shape[0]:
            probability = F.normalize(unary_affs, p=2, dim=-1)
            probability = self.softmax(unary_affs.T)
            probability = probability.T
        else:
            probability = F.normalize(unary_affs, p=2, dim=-2)
            probability = self.softmax(unary_affs)

        binary_m, index_10 = self.sinkhorn(probability)
        
        # mixup both nodes and edges.
        to_be_mixed_z_t = torch.sparse.mm(binary_m, x_t)
        edge_s = torch.sparse_coo_tensor(indices=edge_index_s, values=torch.ones(edge_index_s.shape[1]), size=(len(x_s), len(x_s)), device=edge_index_s.device)
        edge_t = torch.sparse_coo_tensor(indices=edge_index_t, values=torch.ones(edge_index_t.shape[1]), size=(len(x_t), len(x_t)), device=edge_index_t.device)
        
        to_be_mixed_edge_t = torch.sparse.mm(binary_m, edge_t)
        to_be_mixed_edge_t = torch.sparse.mm(to_be_mixed_edge_t, binary_m.transpose(0, 1))
        
        assert x_s.shape[0] == to_be_mixed_z_t.shape[0], print(x_s.shape, to_be_mixed_z_t.shape, binary_m.shape, x_t.shape)
        x_mixed = x_s * lam + to_be_mixed_z_t * (1 - lam)
        
        edge_mixed = edge_s * lam + to_be_mixed_edge_t * (1 - lam)
        edge_index_mixed = edge_mixed._indices()
        z_mixed = self.encoder(x_mixed, edge_index_mixed)
        
        # project_s, project_t, project_mixed = self.project(z_s), self.project(z_t), self.project(z_mixed)

        src_mix_pro = torch.mm(z_s, z_mixed.transpose(0, 1))
        if z_s.shape[0] > z_mixed.shape[0]:
            src_mix_pro = F.normalize(src_mix_pro, p=2, dim=-1)
            src_mix_pro = self.softmax(src_mix_pro.T)
            src_mix_pro = tgt_mix_pro.T
        else:
            src_mix_pro = F.normalize(src_mix_pro, p=2, dim=-2)
            src_mix_pro = self.softmax(src_mix_pro)
        
        tgt_mix_pro = torch.mm(torch.sparse.mm(binary_m, z_t), z_mixed.transpose(0, 1))
        if z_t.shape[0] > z_mixed.shape[0]:
            tgt_mix_pro = F.normalize(tgt_mix_pro, p=2, dim=-1)
            tgt_mix_pro = self.softmax(tgt_mix_pro.T)
            tgt_mix_pro = tgt_mix_pro.T
        else:
            tgt_mix_pro = F.normalize(tgt_mix_pro, p=2, dim=-2)
            tgt_mix_pro = self.softmax(tgt_mix_pro)

        
        return  src_mix_pro, tgt_mix_pro, probability, binary_m.to_dense(), binary_m, index_10
    
    def loss(self, src_mix_pro, tgt_mix_pro, pred_softmax_m, pred_permutation_m, lam):
        num_nodes = pred_softmax_m.shape[0]
        loss_perm = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(num_nodes)
        return loss_perm


class matching_mixup_yan_sinkhorn(nn.Module):
    def __init__(self):
        super(matching_mixup_yan_sinkhorn, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)
    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True, lam=None):

        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)

        unary_affs = self.affinity(z_s, z_t)

        perm = torch.randperm(int(x_s.shape[0]))
        mixed_x_s = x_s * (1 - lam) + lam * x_s[perm]
        mixed_z_s = self.encoder(mixed_x_s, edge_index_s, edge_attr_s)

        mixed_unary_affs = self.affinity(mixed_z_s, z_t)

        if x_s.shape[0] > x_t.shape[0]:

            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            probability = self.softmax(unary_affs.T)
            probability = probability.T

            mixed_unary_affs = F.normalize(mixed_unary_affs, p=2, dim=-1)
            mixed_probability = self.softmax(mixed_unary_affs.T)
            mixed_probability = mixed_probability.T
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            probability = self.softmax(unary_affs)

            mixed_unary_affs = F.normalize(mixed_unary_affs, p=2, dim=-2)
            mixed_probability = self.softmax(mixed_unary_affs)
        
        binary_m, index_10 = self.sinkhorn(unary_affs)
        
        return probability, binary_m.to_dense(), binary_m, index_10, mixed_probability, perm
        

class matching_mixup_tango_sinkhorn_(nn.Module):
    # feature mixup
    def __init__(self) -> None:
        super(matching_mixup_tango_sinkhorn_, self).__init__()       
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True, lam=None):
        z_s = self.encoder(x_s, edge_index_s)
        z_t = self.encoder(x_t, edge_index_t)

        unary_affs = self.affinity(z_s, z_t)

        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            # probability = self.softmax(unary_affs.T)
            # probability = probability.T
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            # probability = self.softmax(unary_affs)
        probability = unary_affs
        binary_m, index_10 = self.sinkhorn(probability)

        # synthesis mixup data: lam * anchor + （1-lam) * positive
        to_be_mixed_z_t = torch.sparse.mm(binary_m, z_t)
        mixed_anc_pos = z_s * lam + to_be_mixed_z_t * (1 - lam)
        
        # # random permutation to postive to generative negative
        # perm = torch.randperm(int(to_be_mixed_z_t.shape[0]))
        # permutation = 

        # lam * anchor + (1-lam) * negative
        mixed_anc_neg = z_s * lam + to_be_mixed_z_t[perm] * (1-lam)

        mixed_affs = self.affinity(z_s, mixed_anc_neg)
       
        return probability, binary_m.to_dense(), binary_m, index_10, mixed_affs, perm

class matching_mixup_tango_sinkhorn(nn.Module):
    # input mixup
    def __init__(self) -> None:
        super(matching_mixup_tango_sinkhorn, self).__init__()       
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True, lam=None):
        z_s = self.encoder(x_s, edge_index_s)
        z_t = self.encoder(x_t, edge_index_t)

        unary_affs = self.affinity(z_s, z_t)

        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            # probability = self.softmax(unary_affs.T)
            # probability = probability.T
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            # probability = self.softmax(unary_affs)
        probability = unary_affs
        binary_m, index_10 = self.sinkhorn(probability)

        # synthesis mixup data: lam * anchor + （1-lam) * positive
        to_be_mixed_x_t = torch.sparse.mm(binary_m, x_t)
        mixed_anc_pos = z_s * lam + to_be_mixed_x_t * (1 - lam)
        
        # random permutation to postive to generative negative
        perm = torch.randperm(int(to_be_mixed_x_t.shape[0]))
        # lam * anchor + (1-lam) * negative
        mixed_anc_neg = z_s * lam + to_be_mixed_z_t[perm] * (1-lam)

        mixed_affs = self.affinity(z_s, mixed_anc_neg)
       
        return probability, binary_m.to_dense(), binary_m, index_10, mixed_affs, perm


class matching_mixup_tango_sinkhorn_sup(nn.Module):
    def __init__(self) -> None:
        super(matching_mixup_tango_sinkhorn_sup, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, gt_y, norm=True, lam=None):
        z_s = self.encoder(x_s, edge_index_s)
        z_t = self.encoder(x_t, edge_index_t)

        unary_affs = self.affinity(z_s, z_t)
        
        if not self.training:
            if x_s.shape[0] > x_t.shape[0]:
                unary_affs = F.normalize(unary_affs, p=2, dim=-1)
                # probability = self.softmax(unary_affs.T)
                # probability = probability.T
            else:
                unary_affs = F.normalize(unary_affs, p=2, dim=-2)
                # probability = self.softmax(unary_affs)
            probability = unary_affs
            s, binary_m, index_10 = self.sinkhorn(unary_affs)

        # synthesis mixup data: lam * anchor + （1-lam) * positive
        gt = torch.sparse_coo_tensor(indices= gt_y, values=torch.ones(gt_y.size(1)), size=[x_s.shape[0], x_t.shape[0]], device=z_s.device)
        to_be_mixed_z_t = torch.sparse.mm(gt, z_t)
        # mixed_anc_pos = z_s * lam + to_be_mixed_z_t * (1 - lam)

        # random permutation to postive to generative negative
        # perm = torch.randperm(int(to_be_mixed_z_t.shape[0]))
        perm = torch.arange(0, int(to_be_mixed_z_t.shape[0]))

        mixed_anc_neg = z_s * lam + to_be_mixed_z_t[perm] * (1 - lam)

        mixed_affs = self.affinity(z_s, mixed_anc_neg)
        if x_s.shape[0] > x_t.shape[0]:
            mixed_affs = F.normalize(mixed_affs, p=2, dim=-1)
        else:
            mixed_affs = F.normalize(mixed_affs, p=2, dim=-2)
        if self.training:
            mixed_affs_s, _, _ = self.sinkhorn(mixed_affs)
        

        # return s, probability, binary_m.to_dense(), binary_m, index_10, mixed_affs, perm
        return None if self.training else s, \
            None if self.training else probability, \
                None if self.training else binary_m.to_dense(), \
                    None if self.training else binary_m, \
                        None if self.training else index_10, \
                            mixed_affs_s if self.training else mixed_affs, perm

class matching_mixup_tango_sup(nn.Module):
    def __init__(self) -> None:
        super(matching_mixup_tango_sup, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1) 
                  
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, gt_y, norm=True, lam=None):
        z_s = self.encoder(x_s, edge_index_s)
        z_t = self.encoder(x_t, edge_index_t)

        unary_affs = self.affinity(z_s, z_t)
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            probability = self.softmax(unary_affs.T)
            probability = probability.T
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            probability = self.softmax(unary_affs)

        if not self.training:
            device = x_s.device
            if x_s.shape[0] > x_t.shape[0]:
                probability = probability.T
            
            row = torch.tensor([i for i in range(probability.size(0))]).to(device)
            cols_10 = []
            for slice in range(probability.size(0) // 512 + 1):
                s_slice = probability[slice * 512: (slice+1) * 512].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
            col = torch.argmax(probability, dim=-1).to(device)

            assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
            if x_s.shape[0] > x_t.shape[0]:
                indices = torch.stack((col, row), dim=0).to(device)
            else:
                indices = torch.stack((row, col), dim=0).to(device)
            binary_m = torch.sparse_coo_tensor(indices= indices, values=torch.ones(len(row)).to(device), size=[x_s.shape[0], x_t.shape[0]], device=device)
            index_10 = cols_10.T if x_s.shape[0] > x_t.shape[0] else cols_10
            if x_s.shape[0] > x_t.shape[0]:
                probability = probability.T


        # synthesis mixup data: lam * anchor + （1-lam) * positive
        gt = torch.sparse_coo_tensor(indices= gt_y, values=torch.ones(gt_y.size(1)), size=[x_s.shape[0], x_t.shape[0]], device=z_s.device)
        to_be_mixed_z_t = torch.sparse.mm(gt, z_t)

        # random permutation to postive to generative negative
        perm = torch.randperm(int(to_be_mixed_z_t.shape[0]))

        mixed_anc_neg = z_s * lam + to_be_mixed_z_t[perm] * (1 - lam)

        mixed_affs = self.affinity(z_s, mixed_anc_neg)
        if x_s.shape[0] > x_t.shape[0]:
            mixed_affs = F.normalize(mixed_affs, p=2, dim=-1)
            mixed_propability = self.softmax(mixed_affs.T)
            mixed_propability = mixed_propability.T

        else:
            mixed_affs = F.normalize(mixed_affs, p=2, dim=-2)
            mixed_propability = self.softmax(mixed_affs)
        
        return probability, None if self.training else binary_m, None if self.training else index_10, mixed_propability, perm


class matching_sparse_sinkhorn_wasdis(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_wasdis, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
                              cat=True, lin=True, dropout=0.5)
        # self.encoder = GatCNN(in_channels=768, out_channels=768, num_layers=1, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        # self.encoder = MyEmbedder(n_head=1, f_in=768, f_out=768, bias=True)

        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        # self.sinkhorn = Sinkhorn_sparse(max_iter=10)
        # self.sinkhorn = Sinkhorn_sparse_gumbel(max_iter=10)
        self.sinkhorn = Sinkhorn_sparse_top2(max_iter=10)
        # self.hung = hungarian_sparse


    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        # z_s = self.encoder(x_s)
        # z_t = self.encoder(x_t)
        z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        z_t = self.encoder(x_t, edge_index_t, edge_attr_t)
        # unary_affs = torch.mm(z_s, z_t.transpose(0, 1))
        unary_affs = self.affinity(z_s, z_t)
        
        
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            s = self.softmax(unary_affs.T)
            s = s.T
            
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            s = self.softmax(unary_affs)
        
        probability = unary_affs
        _, binary_m, index_10, rival_index = self.sinkhorn(unary_affs)
        # binary_m = self.hung(probability)
        
        # wasserstein distance 
        
        # print(s[binary_m._indices()[0], binary_m._indices()[1]][:5], s[rival_index._indices()[0], rival_index._indices()[1]][:5])
        return s, probability, binary_m.to_dense(), binary_m, index_10, rival_index

def cos_sim(z_s, z_t):
    unary_affs_ = []
    for i in range(z_s.shape[0]):
        unary_affs = torch.nn.CosineSimilarity()(z_s[i], z_t)
        unary_affs_.append(unary_affs.view(1, -1))
    
    return torch.cat(unary_affs_, dim=0).to(z_s.device)
        

class matching_sparse_sinkhorn_norm(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_norm, self).__init__()
        # self.encoder = RelCNN(in_channels=300, out_channels=300, num_layers=3,batch_norm=True,
        #                       cat=True, lin=True, dropout=0.5)
        self.gnn_num_layer = 2
        for i in range(self.gnn_num_layer):
            gnn_layer = RelConv(in_channels=300, out_channels=300)
            self.add_module('gnn_layer_{}'.format(i), gnn_layer)
        
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse_rpcl(max_iter=10, epsilon=50)
        
        self.hungarian = hungarian_sparse
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        # z_s = self.encoder(x_s, edge_index_s, edge_attr_s)
        # z_t = self.encoder(x_t, edge_index_t, edge_attr_t)
        # every layer affinity
        unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        for i in range(self.gnn_num_layer):
            gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
            x_s = gnn_layer(x_s, edge_index_s)
            x_t = gnn_layer(x_t, edge_index_t)
            x_s = F.normalize(x_s, p=2, dim=-1)
            x_t = F.normalize(x_t, p=2, dim=-1)
            unary_affs += torch.mm(x_s, x_t.transpose(0, 1))
        unary_affs /= (self.gnn_num_layer+1)

        # # SEU
        # edge_index_s = torch.sparse_coo_tensor(indices=edge_index_s, values=torch.ones(edge_index_s.shape[1]).to(x_s.device), size=[x_s.shape[0], x_s.shape[0]])
        # edge_index_t = torch.sparse_coo_tensor(indices=edge_index_t, values=torch.ones(edge_index_t.shape[1]).to(x_t.device), size=[x_t.shape[0], x_t.shape[0]])

        # unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        # for _ in range(self.gnn_num_layer):
        #     x_s = torch.sparse.mm(edge_index_s, x_s)
        #     x_s = F.normalize(x_s, p=2, dim=-1)
        #     x_t = torch.sparse.mm(edge_index_t, x_t)
        #     x_t = F.normalize(x_t, p=2, dim=-1)
        #     unary_affs += torch.mm(x_s, x_t.transpose(0,1))
        # unary_affs /= (self.gnn_num_layer+1)
        
            

        # z_s = x_s
        # z_t = x_t
        # z_s = F.normalize(z_s, p=2, dim=-1)
        # z_t = F.normalize(z_t, p=2, dim=-1)
        
        # unary_affs = cos_sim(z_s, z_t)
        # unary_affs = torch.mm(z_s, z_t.transpose(0, 1))
        # unary_affs = self.affinity(z_s, z_t)
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
        else: 
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
        # if x_s.shape[0] > x_t.shape[0]:
            
        #     s = self.softmax(unary_affs.T)
        #     s = s.T
        
        # else:
        #     s = self.softmax(unary_affs)
        
        
        probability = unary_affs
        # binary_m = self.hungarian(probability)
        _, binary_m, index_10 = self.sinkhorn(probability.detach())

        # # compare the results between hungarian and sinkhorn
        # if x_s.shape[0] > x_t.shape[0]:
        #     print(binary_m_hung._indices()[0] == binary_m_sink._indices()[0])
        #     mis_consis = torch.nonzero(~(binary_m_hung._indices()[0] == binary_m_sink._indices()[0]))
        # else:
        #     mis_consis = torch.nonzero(~(binary_m_hung._indices()[1] == binary_m_sink._indices()[1]))
        
        # print(mis_consis.shape)

        # print(set(mis_consis.view(-1).tolist())&set(duplicate_indices))
        # print(len(set(mis_consis.view(-1).tolist())&set(duplicate_indices)))
        # print(len(set(mis_consis.view(-1).tolist())&set(duplicate_indices))/ mis_consis.shape[0])
        # exit()

        # s, _, _ = self.sinkhorn(s.detach())
        # print(torch.topk(s,k=5))
        # return s.to('cuda:0'), probability.to('cuda:0') if not self.training else probability,\
        #       binary_m.to_dense().to('cuda:0') if not self.training else binary_m.to_dense(),\
        #           binary_m.to('cuda:0') if not self.training else binary_m, \
        #             index_10.to('cuda:0') if not self.training else index_10

        return None, probability, binary_m.to_dense(), binary_m, index_10 if not self.training else None
    

class matching_mixup_tango_hungarian(nn.Module):
    def __init__(self) -> None:
        super(matching_mixup_tango_hungarian, self).__init__()
        self.encoder = RelCNN(in_channels=300, out_channels=256, num_layers=3,batch_norm=False,
               cat=True, lin=True, dropout=0.5)
        self.affinity = Affinity(d=256)
        self.softmax = nn.Softmax(dim=-1)
        # self.sinkhorn = Sinkhorn_sparse(max_iter=10)
        self.hungarian = hungarian_sparse

    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t, norm=True, lam=None):
        z_s = self.encoder(x_s, edge_index_s)
        z_t = self.encoder(x_t, edge_index_t)

        

        
        # unary_affs = torch.mm(z_s, z_t.transpose(0,1))
        unary_affs = self.affinity(z_s, z_t)
        # if x_s.shape[0] > x_t.shape[1]:
        #     unary_affs = F.normalize(unary_affs, p=2, dim=-1)
        # else:
        #     unary_affs = F.normalize(unary_affs, p=2, dim=-2)
        
        probability = unary_affs
        binary_m = self.hungarian(probability)

        # synthesis mixup data: lam * anchor + （1-lam) * positive
        to_be_mixed_z_t = torch.sparse.mm(binary_m, z_t)
        mixed_anc_pos = z_s * lam + to_be_mixed_z_t * (1 - lam)
        
        # random permutation to postive to generative negative
        perm = torch.randperm(int(to_be_mixed_z_t.shape[0]))
        
        # lam * anchor + (1-lam) * negative
        mixed_anc_neg = z_s * lam + to_be_mixed_z_t[perm] * (1-lam)

        mixed_affs = self.affinity(z_s, mixed_anc_neg)
        return probability, binary_m.to_dense(), binary_m, None, mixed_affs, perm
        
class matching_sparse_sinkhorn_rpcl(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_rpcl, self).__init__()
        self.gnn_num_layer = 2
        for i in range(self.gnn_num_layer):
            if i == 0:
                gnn_layer = RelConv_(in_channels=300, out_channels=300)
                # gnn_layer = GatCNN(in_channels=768, out_channels=768, num_layers=1, batch_norm=False, 
                            #    cat=True, lin=True, dropout=0.5)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            else:
                gnn_layer = RelConv_(in_channels=300, out_channels=300)
                # gnn_layer = GatCNN(in_channels=768, out_channels=768, num_layers=1, batch_norm=False,
                                #    cat=True, lin=True, dropout=0.5)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            
        self.sinkhorn = Sinkhorn_sparse_rpcl(max_iter=10, epsilon=50)
        
        self.win_m = 0.05
        self.cos_win_m = math.cos(self.win_m)
        self.sin_win_m = math.sin(self.win_m)

        self.rival_m = 0.01
        self.cos_rival_m = math.cos(self.rival_m)
        self.sin_rival_m = math.sin(self.rival_m)
    
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        
        for i in range(self.gnn_num_layer):
            gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
            x_s = gnn_layer(x_s, edge_index_s)
            x_t = gnn_layer(x_t, edge_index_t)
            
            x_s = F.normalize(x_s, p=2, dim=-1)
            x_t = F.normalize(x_t, p=2, dim=-1)
            unary_affs += torch.mm(x_s, x_t.transpose(0, 1))
            # unary_affs += torch.mm(x_s, x_t.transpose(0, 1))

        unary_affs /= (self.gnn_num_layer + 1)  
        # unary_cos /= (self.gnn_num_layer + 1)


        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-1)
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-2)
        
        probability = unary_affs
        
        rival, binary_m, index_10 = self.sinkhorn(probability.detach())


        # # add pseudo penalty to the winner
        # # cos(\theta + m)
        # win_cos_theta = probability[binary_m._indices()[0], binary_m._indices()[1]]
        # win_cos_theta = torch.min(win_cos_theta, torch.tensor(1.0))
        # win_cos_theta = torch.max(win_cos_theta, torch.tensor(-1.0))
        # win_sin_theta = torch.sqrt(1.0 - torch.pow(win_cos_theta, 2))
        # win_cos_theta_m = win_cos_theta * self.cos_win_m - win_sin_theta * self.sin_win_m
        # probability[binary_m._indices()[0], binary_m._indices()[1]] = torch.where(probability[binary_m._indices()[0], binary_m._indices()[1]] > 0, \
        #                                                                           win_cos_theta_m, probability[binary_m._indices()[0], binary_m._indices()[1]]) 
        
        # # sub pseudo penalty to the rival
        # # cos(\theta - m)
        # rival_cos_theta = probability[rival._indices()[0], rival._indices()[1]]
        # rival_cos_theta = torch.min(rival_cos_theta, torch.tensor(1.0))
        # rival_sin_theta = torch.sqrt(1.0 - torch.pow(rival_cos_theta, 2))
        # rival_cos_theta_m = rival_cos_theta * self.cos_rival_m + rival_sin_theta * self.sin_rival_m
        # probability[rival._indices()[0], rival._indices()[1]] = torch.where(probability[rival._indices()[0], rival._indices()[1]] > 0, rival_cos_theta_m, \
        #                                                                     probability[rival._indices()[0], rival._indices()[1]])

        return None, probability, binary_m.to_dense(), binary_m, index_10 if not self.training else None
 
class matching_sparse_sinkhorn_labse(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_labse, self).__init__()
        self.gnn_num_layer = 1
        for i in range(self.gnn_num_layer):
            if i == 0:
                gnn_layer = RelConv_(in_channels=538, out_channels=16)
                # gnn_layer = GATConv(in_channels=768, out_channels=128)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            else:
                gnn_layer = RelConv_(in_channels=32, out_channels=32)
                # gnn_layer = GATConv(in_channels=128, out_channels=128)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
        # self.encoder = GATConv(in_channels = 768, out_channels = 768, heads = 1, concat = False, dropout=0.3)
        # self.encoder = GatCNN(in_channels=768, out_channels=128, num_layers=2, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        # self.sinkhorn = Sinkhorn_sparse_rpcl(max_iter=10, epsilon=100)
        self.sinkhorn = Sinkhorn_sparse(max_iter=20)
        self.hungarian = hungarian_sparse
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        x_s = F.normalize(x_s, p=2, dim=-1)
        x_t = F.normalize(x_t, p=2, dim=-1) 
        unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        for i in range(self.gnn_num_layer):
            gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
            x_s = gnn_layer(x_s, edge_index_s)
            x_t = gnn_layer(x_t, edge_index_t)
            x_s = F.normalize(x_s, p=2, dim=-1)
            x_t = F.normalize(x_t, p=2, dim=-1)
        
        unary_affs += torch.mm(x_s, x_t.transpose(0,1))

        unary_affs =  (unary_affs / (self.gnn_num_layer + 1)) 
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-1)
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-2)
        
        probability = unary_affs
        
        rival, binary_m, index_10 = self.sinkhorn(probability.detach())
        return None, probability, binary_m.to_dense(), binary_m, index_10 if not self.training else None

class matching_sparse_sinkhorn_slot(nn.Module):
    def __init__(self) -> None:
        super(matching_sparse_sinkhorn_slot, self).__init__()
        self.gnn_num_layer = 9
        for i in range(self.gnn_num_layer):
            if i == 0:
                gnn_layer = RelConv_(in_channels=538, out_channels=128)
                # gnn_layer = GATConv(in_channels=768, out_channels=128)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            elif i == 1:
                gnn_layer = RelConv_(in_channels=128, out_channels=128)
                # gnn_layer = GATConv(in_channels=128, out_channels=128)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
            else:
                gnn_layer = RelConv_(in_channels=128, out_channels=128)
                # gnn_layer = GATConv(in_channels=128, out_channels=128)
                self.add_module('gnn_layer_{}'.format(i), gnn_layer)
        
        # self.encoder = GATConv(in_channels = 768, out_channels = 768, heads = 1, concat = False, dropout=0.3)
        # self.encoder = GatCNN(in_channels=768, out_channels=128, num_layers=2, batch_norm=False, 
        #                       cat=True, lin=True, dropout=0.5)
        self.affinity = Parameter(Tensor(3906, 1118))
        self.sinkhorn = Sinkhorn_sparse_rpcl(max_iter=20, epsilon=50)
        # self.sinkhorn = Sinkhorn_sparse(max_iter=20)
        # self.hungarian = hungarian_sparse
    def forward(self, x_s, edge_index_s, edge_attr_s, batch_s,
                      x_t, edge_index_t, edge_attr_t, batch_t,):
        # edge_1 = torch.sparse_coo_tensor(indices=edge_index_s, values=torch.ones(edge_index_s.shape[1]).to(x_s.device), size=[x_s.shape[0], x_s.shape[0]],device=x_s.device).to_dense()
        # edge_2 = torch.sparse_coo_tensor(indices=edge_index_t, values=torch.ones(edge_index_t.shape[1]).to(x_s.device), size=[x_t.shape[0], x_t.shape[0]],device=x_t.device).to_dense()
        # edge_1 = F.normalize(edge_1, p=2, dim=-1)
        # edge_2 = F.normalize(edge_2, p=2, dim=-2)
        # unary_affs = edge_1 @ self.affinity @ edge_2.T
        # x_s = F.normalize(x_s, p=2, dim=-1)
        # x_t = F.normalize(x_t, p=2, dim=-1)
        # ###################### 
        # # can work
        # unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        # for i in range(self.gnn_num_layer):
        #     gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
        #     x_s = gnn_layer(x_s, edge_index_s)
        #     x_t = gnn_layer(x_t, edge_index_t)
        #     x_s = F.normalize(x_s, p=2, dim=-1)
        #     x_t = F.normalize(x_t, p=2, dim=-1)
        
        #     unary_affs += torch.mm(x_s, x_t.transpose(0,1))
        
        
        # x_s = F.normalize(x_s, p=2, dim=-1)
        # x_t = F.normalize(x_t, p=2, dim=-1)
        unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        for i in range(self.gnn_num_layer):
            gnn_layer = getattr(self, 'gnn_layer_{}'.format(i))
            x_s = gnn_layer(x_s, edge_index_s)
            x_t = gnn_layer(x_t, edge_index_t)
            x_s = F.normalize(x_s, p=2, dim=-1)
            x_t = F.normalize(x_t, p=2, dim=-1)
            # x_s = F.relu(x_s)
            # x_t = F.relu(x_t)
        
            unary_affs += torch.mm(x_s, x_t.transpose(0,1))
        
        

        unary_affs =  (unary_affs / (self.gnn_num_layer + 1)) 
        if x_s.shape[0] > x_t.shape[0]:
            unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-1)
        else:
            unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            # unary_cos = F.normalize(unary_cos, p=2, dim=-2)
        
        probability = unary_affs
        
        rival, binary_m, index_10 = self.sinkhorn(probability.detach())
        # binary_m = self.hungarian(probability)
        
        return None, probability, binary_m.to_dense(), binary_m, index_10 if not self.training else None
        # return None, probability, binary_m.to_dense(), binary_m, None
     