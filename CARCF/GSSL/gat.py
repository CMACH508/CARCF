import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch.nn import Linear as Lin, BatchNorm1d as BN


import torch.nn as nn
from torch.nn import *

from utils.sinkhorn import Sinkhorn_sparse

class GatCNN(torch.nn.Module):
    def __init__(self, in_channels, out_channels, num_layers, batch_norm=False, 
                 cat=True, lin=True, dropout=0.0) -> None:
        super(GatCNN, self).__init__()

        self.in_channels = in_channels
        self.num_layers = num_layers
        self.batch_norm = batch_norm
        self.cat = cat
        self.lin = lin
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        # self.batch_norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(GATConv(in_channels = in_channels, out_channels = out_channels, heads = 1, concat = False, dropout=0.3))
            # self.batch_norms.append(BN(out_channels))
            in_channels = out_channels
        
        if self.cat:
            in_channels = self.in_channels + num_layers * out_channels
        else:
            in_channels = out_channels

        if self.lin:
            self.out_channels = out_channels
            self.final = Lin(in_channels, out_channels)
        else:
            self.out_channels = in_channels
        
    def forward(self, x, edge_index, *args):
        xs = [x]
        # for conv, batch_norm in zip(self.convs, self.batch_norms):
        #     x = conv(xs[-1], edge_index)
        #     x = batch_norm(F.relu(x)) if self.batch_norm else F.relu(x)
        #     x = F.dropout(x, p=self.dropout, training=self.training)
        #     xs.append(x)
        for conv in self.convs:
            x = conv(xs[-1], edge_index)
            x = F.normalize(x, p=2, dim=1)
            xs.append(x)
        xs[0] = F.normalize(xs[0], p=2, dim=1)
        x = torch.cat(xs, dim=-1) if self.cat else xs[-1]
        x = self.final(x) if self.lin else x
        x = F.normalize(x, p=2, dim=1)
        return x

    def __repr__(self):
        return ('{}({}, {}, num_layers={}, batch_norm={}, cat={}, lin={}, '
                'dropout={})').format(self.__class__.__name__,
                                      self.in_channels, self.out_channels,
                                      self.num_layers, self.batch_norm,
                                      self.cat, self.lin, self.dropout)

class EASolver(nn.Module):
    def __init__(self):
        super(EASolver, self).__init__()
        self.softmax = nn.Softmax(dim=-1)
        self.sinkhorn = Sinkhorn_sparse(max_iter=10)
    
    def forward(self, x_s, x_t):
        unary_affs = torch.mm(x_s, x_t.transpose(0, 1))
        
        if x_s.shape[0] > x_t.shape[0]:
            # unary_affs = F.normalize(unary_affs, p=2, dim=-1)
            probability = self.softmax((unary_affs*50).T)
            probability = probability.T
        else:
            # unary_affs = F.normalize(unary_affs, p=2, dim=-2)
            probability = self.softmax(unary_affs*50)
        
        binary_m, index_10 = self.sinkhorn(unary_affs)
        # binary_m = self.hung(probability)
        return probability, binary_m.to_dense(), binary_m, index_10



class SelfKGEmbedder(nn.Module):
    def __init__(self, n_head, f_in, f_out, bias):
        super(SelfKGEmbedder, self).__init__()
        self.center_norm = False
        self.neighbor_norm = True
        self.combine = True
        self.emb_norm = True

        self.attn = BatchMultiHeadGraphAttention(n_head, f_in, f_out, bias )
        
        self.attn_mlp = nn.Sequential(
            nn.Linear(768 * 2, 768),
        )

        # loss
        self.criterion = NCESoftmaxLoss()

        # batch queue
        self.batch_queue = []

    def contrastive_loss(self, pos_1, pos_2, neg_value):
        bsz = pos_1.shape[0]
        l_pos = torch.bmm(pos_1.view(bsz, 1, -1), pos_2.view(bsz, -1, 1))
        l_pos = l_pos.view(bsz, 1)
        l_neg = torch.mm(pos_1.view(bsz, -1), neg_value.t())
        logits = torch.cat((l_pos, l_neg), dim=1)
        
        logits = logits.squeeze().contiguous()
        return self.criterion(logits / 0.08)

    def update(self, network: nn.Module):
        for key_param, query_param in zip(self.parameters(), network.parameters()):
            key_param.data *= 0.9999
            key_param.data += (1 - 0.9999) * query_param.data
        self.eval()

    def forward(self, batch):
        device = batch.device
        batch_in = batch[:, :, :768]
        adj = batch[:, :, 768:]

        center = batch_in[:, 0].to(device)
        center_neigh = batch_in.to(device)

        for i in range(0, 1):
            center_neigh = self.attn(center_neigh, adj.bool()).squeeze(1)
        
        center_neigh = center_neigh[:, 0]
        
        if self.center_norm:
            center = F.normalize(center, p=2, dim=1)
        if self.neighbor_norm:
            center_neigh = F.normalize(center_neigh, p=2, dim=1)
        if self.combine:
            out_hat = torch.cat((center, center_neigh), dim=1)
            out_hat = self.attn_mlp(out_hat)
            if self.emb_norm:
                out_hat = F.normalize(out_hat, p=2, dim=1)
        else:
            out_hat = center_neigh

        return out_hat


class BatchMultiHeadGraphAttention(nn.Module):
    def __init__(self, n_head, f_in, f_out, bias=True):
        super(BatchMultiHeadGraphAttention, self).__init__()
        self.n_head = n_head
        self.w = Parameter(torch.Tensor(n_head, f_in, f_out))
        self.a_src = Parameter(torch.Tensor(n_head, f_out, 1))
        self.a_dst = Parameter(torch.Tensor(n_head, f_out, 1))

        self.leaky_relu = nn.LeakyReLU(negative_slope=0.2)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(0.3)
        if bias:
            self.bias = Parameter(torch.Tensor(f_out))
            nn.init.constant_(self.bias, 0)
        else:
            self.register_parameter('bias', None)

        nn.init.xavier_uniform_(self.w)
        nn.init.xavier_uniform_(self.a_src)
        nn.init.xavier_uniform_(self.a_dst)

    def forward(self, h, adj):
        device = h.device
        bs, n = h.size()[:2]  # h is of size bs x n x f_in
        h_prime = torch.matmul(h.unsqueeze(1), self.w)  # bs x n_head x n x f_out
        attn_src = torch.matmul(torch.tanh(h_prime), self.a_src)  # bs x n_head x n x 1
        attn_dst = torch.matmul(torch.tanh(h_prime), self.a_dst)  # bs x n_head x n x 1
        attn = attn_src.expand(-1, -1, -1, n) + attn_dst.expand(-1, -1, -1, n).permute(0, 1, 3, 2)  # bs x n_head x n x n

        attn = self.leaky_relu(attn)
        mask = ~(adj.unsqueeze(1) | torch.eye(adj.shape[-1]).bool().to(device))  # bs x 1 x n x n
        attn.data.masked_fill_(mask, float("-inf"))
        attn = self.softmax(attn)  # bs x n_head x n x n
        attn = self.dropout(attn)
        # logging.info("attn: ", attn)
        # logging.info("attn.shape: ", attn.shape)
        output = torch.matmul(attn, h_prime)  # bs x n_head x n x f_out
        if self.bias is not None:
            return output + self.bias
        else:
            return output

class NCESoftmaxLoss(nn.Module):

    def __init__(self):
        super(NCESoftmaxLoss, self).__init__()
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x):
        device = x.device
        batch_size = x.shape[0]
        x = x.squeeze()
        label = torch.zeros([batch_size]).to(device).long()
        loss = self.criterion(x, label)
        return loss