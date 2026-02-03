import torch
from torch.nn import Linear as Lin, BatchNorm1d as BN
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import to_dense_batch

from torch_geometric.nn import GCNConv, GINConv, GATConv

def to_sparse(x, mask):
    return x[mask]

class RelConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super(RelConv, self).__init__(aggr='mean')

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.lin1 = Lin(in_channels, out_channels, bias=False)
        self.lin2 = Lin(in_channels, out_channels, bias=False)
        self.root = Lin(in_channels, out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.root.reset_parameters()

    def forward(self, x, edge_index, edge_weight=None, x_cen=None):
        """"""
        self.flow = 'source_to_target'
        out1 = self.propagate(edge_index, x=self.lin1(x), edge_weight=edge_weight)
        self.flow = 'target_to_source'
        out2 = self.propagate(edge_index, x=self.lin2(x), edge_weight=edge_weight)
        return self.root(x_cen) + out1 + out2 if x_cen is not None else self.root(x) + out1 + out2

    def message(self, x_j, edge_weight):
        return torch.mul(edge_weight.view(-1, 1), x_j)

    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)

class RelConv_(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super(RelConv_, self).__init__(aggr='mean')

        self.in_channels = in_channels
        self.out_channels = out_channels

        self.lin1 = Lin(in_channels, out_channels, bias=False)
        self.lin2 = Lin(in_channels, out_channels, bias=False)
        self.root = Lin(in_channels, out_channels)

        self.reset_parameters()

    def reset_parameters(self):
        self.lin1.reset_parameters()
        self.lin2.reset_parameters()
        self.root.reset_parameters()

    def forward(self, x, edge_index):
        """"""
        self.flow = 'source_to_target'
        out1 = self.propagate(edge_index, x=self.lin1(x))
        self.flow = 'target_to_source'
        out2 = self.propagate(edge_index, x=self.lin2(x))
        return self.root(x) + out1 + out2

    def message(self, x_j):
        return x_j

    def __repr__(self):
        return '{}({}, {})'.format(self.__class__.__name__, self.in_channels,
                                   self.out_channels)

class RelCNN(torch.nn.Module):
    def __init__(self, in_channels, out_channels, num_layers=1, batch_norm=False,
                 cat=True, lin=True, dropout=0.0):
        super(RelCNN, self).__init__()

        self.in_channels = in_channels
        self.num_layers = num_layers
        self.batch_norm = batch_norm
        self.cat = cat
        self.lin = lin
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            # self.convs.append(GCNConv(in_channels, out_channels))
            self.convs.append(RelConv_(in_channels, out_channels))
            self.batch_norms.append(BN(out_channels))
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

        # self.reset_parameters()

    def reset_parameters(self):
        for conv, batch_norm in zip(self.convs, self.batch_norms):
            conv.reset_parameters()
            batch_norm.reset_parameters()
        if self.lin:
            self.final.reset_parameters()

    def forward(self, x, edge_index, *args):
        """"""
        x = F.normalize(x, p=2, dim=-1)
        xs = [x]

        for conv, batch_norm in zip(self.convs, self.batch_norms):
            x = conv(xs[-1], edge_index)
            x = F.normalize(x, p=2, dim=-1)
            x = batch_norm(F.relu(x)) if self.batch_norm else F.relu(x)
            # x = F.dropout(x, p=self.dropout, training=self.training)
            xs.append(x)

        # x = torch.cat(xs, dim=-1) if self.cat else xs[-1]
        # x = self.final(x) if self.lin else x
        x = torch.sum(torch.stack(xs), dim=0) / self.num_layers
        return x

    def __repr__(self):
        return ('{}({}, {}, num_layers={}, batch_norm={}, cat={}, lin={}, '
                'dropout={})').format(self.__class__.__name__,
                                      self.in_channels, self.out_channels,
                                      self.num_layers, self.batch_norm,
                                      self.cat, self.lin, self.dropout)

class RelCNN_MixUp(torch.nn.Module):
    """ The mixup process is implemented the "Mixup for Node and Graph Classification.
    """
    def __init__(self, in_channels, out_channels, num_layers, batch_norm=False, 
                 cat=True, lin=True, dropout=0.0):
        super(RelCNN_MixUp, self).__init__()

        self.in_channels = in_channels
        self.num_layers = num_layers
        self.batch_norm = batch_norm
        self.cat = cat
        self.lin = lin
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()
        for _ in range(num_layers):
            self.convs.append(RelConv(in_channels, out_channels))
            self.batch_norms.append(BN(out_channels))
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

        self.reset_parameters()

    def reset_parameters(self):
        for conv, batch_norm in zip(self.convs, self.batch_norms):
            conv.reset_parameters()
            batch_norm.reset_parameters()
        if self.lin:
            self.final.reset_parameters()
    
    def forward(self, z_s, edge_index_s, z_t, edge_index_t, mixup=False, binary_m=None, lam=0, *args):

        xs_s, xs_t = [z_s], [z_t]

        for conv, batch_norm in zip(self.convs, self.batch_norms):
            x_s = conv(xs_s[-1], edge_index_s)
            x_s = batch_norm(F.relu(x_s)) if self.batch_norm else F.relu(x_s)
            x_s = F.dropout(x_s, p=self.dropout, training=self.training)
            xs_s.append(x_s)

            x_t = conv(xs_t[-1], edge_index_t)
            x_t = batch_norm(F.relu(x_t)) if self.batch_norm else F.relu(x_t)
            x_t = F.dropout(x_t, p=self.dropout, training=self.training)
            xs_t.append(x_t)
        
        x_s = torch.cat(xs_s, dim=-1) if self.cat else xs_s[-1]
        x_s = self.final(x_s) if self.lin else x_s
        x_t = torch.cat(xs_t, dim=-1) if self.cat else xs_t[-1]
        x_t = self.final(x_t) if self.lin else x_t
        x_mixed_s, x_mixed_t = None, None
        
        if mixup:
            index_layer = 0
            to_be_mixed_z_t = torch.matmul(binary_m, z_t).squeeze(0)
            to_be_mixed_z_s = torch.matmul(binary_m.transpose(1, 2), z_s).squeeze(0)
            
            xs_mixed_s = [xs_s[0] * lam + to_be_mixed_z_t * (1 - lam)]
            xs_mixed_t = [to_be_mixed_z_s * lam +  xs_t[0] * (1 - lam)]
            
            for index_layer in range(self.num_layers):
                x_mix_cen_s = xs_s[index_layer] * lam + torch.matmul(binary_m, xs_t[index_layer]).squeeze(0) * (1 - lam)
                x_mix_s = self.convs[index_layer](xs_s[index_layer], edge_index_s, x_mix_cen_s)
                x_mix_s = self.batch_norms[index_layer](F.relu(x_mix_s)) if self.batch_norm else F.relu(x_mix_s)
                x_mix_s = F.dropout(x_mix_s, p=self.dropout, training=self.training)
                xs_mixed_s.append(x_mix_s)

                x_mix_cen_t = xs_t[index_layer] * (1 - lam) + torch.matmul(binary_m.transpose(1,2), xs_s[index_layer]).squeeze(0) * lam
                x_mix_t = self.convs[index_layer](xs_t[index_layer], edge_index_t, x_mix_cen_t)
                x_mix_t = self.batch_norms[index_layer](F.relu(x_mix_t)) if self.batch_norm else F.relu(x_mix_t)

                x_mix_t = F.dropout(x_mix_t, p=self.dropout, training=self.training)
                xs_mixed_t.append(x_mix_t)
            
            x_mixed_s = torch.cat(xs_mixed_s, dim=-1) if self.cat else xs_mixed_s[-1]
            x_mixed_s = self.final(x_mixed_s) if self.lin else x_mixed_s
            x_mixed_t = torch.cat(xs_mixed_t, dim=-1) if self.cat else xs_mixed_t[-1]
            x_mixed_t = self.final(x_mixed_t) if self.lin else x_mixed_t

        
        return x_s, x_t, x_mixed_s, x_mixed_t


