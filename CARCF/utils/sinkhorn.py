import torch
import torch.nn as nn

class Sinkhorn_sparse(nn.Module):
    def __init__(self, max_iter=10) -> None:
        super(Sinkhorn_sparse, self).__init__()
        self.max_iter = max_iter
    
    # def forward(self, sims, batch_size=256):
    #     s = torch.exp(sims*50)
    #     num_row, num_col = sims.shape
    #     device = sims.device

    #     if num_row > num_col:
    #         s = s.T
    #     for k in range(self.max_iter):
    #         row_slice = []
    #         for slice in range(s.size(0) // batch_size + 1):
    #             s_slice = s[slice * batch_size: (slice+1) * batch_size]
    #             s_slice = s_slice / torch.sum(s_slice, dim=1, keepdim=True)
    #             row_slice.append(s_slice)
    #         s = torch.cat(row_slice, dim=0).T.to(device)
            
    #     # assert s.shape == sims.shape, 'the num of iteration must be even.'
    #     row = torch.tensor([i for i in range(s.size(0))]).to(device)
    #     cols_10 = []
    #     if not self.training:
    #         for slice in range(s.size(0) // batch_size + 1):
    #             s_slice = s[slice * batch_size: (slice+1) * batch_size].cpu()
    #             col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
    #             cols_10.append(col_10)
    #         cols_10 = torch.cat(cols_10, dim=0).to(device)
    #     col = torch.argmax(s, dim=-1).to(device)

    #     assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
    #     if num_row > num_col:
    #         indices = torch.stack((col, row), dim=0).to(device)   
    #     else:
    #         indices = torch.stack((row, col), dim=0).to(device)     
    #     values = torch.ones(len(row)).to(device)
    #     return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10
    
    def forward(self, sims, batch_size=256):
        s = torch.exp(sims*100)
        num_row, num_col = sims.shape
        device = sims.device

        for k in range(self.max_iter):
            row_slice = []
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size]
                s_slice = s_slice / torch.sum(s_slice, dim=1, keepdim=True)
                row_slice.append(s_slice)
            s = torch.cat(row_slice, dim=0).T.to(device)

        if num_row > num_col:
            s = s.T   
            
        # assert s.shape == sims.shape, 'the num of iteration must be even.'
        row = torch.tensor([i for i in range(s.size(0))]).to(device)
        cols_10 = []
        if not self.training:
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
        col = torch.argmax(s, dim=-1).to(device)

        assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
        if num_row > num_col:
            indices = torch.stack((col, row), dim=0).to(device)   
        else:
            indices = torch.stack((row, col), dim=0).to(device)     
        values = torch.ones(len(row)).to(device)
        return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10
    

class Sinkhorn_topk_sparse(nn.Module):
    def __init__(self, max_iter=50) -> None:
        super(Sinkhorn_topk_sparse, self).__init__()
        self.max_iter = max_iter
    
    def forward(self, sims, device):
        s = sims * 50
        num_row, num_col = s.shape[1], s.shape[2]
        if num_row >= num_col:
            s = s.t()

        for _ in range(self.max_iter):
            s = s - s.logsumexp(dim=2).unsqueeze(-1)
            s = s - s.logsumexp(dim=1)
            
        col = (-s).argKmin(K=1, dim=2).squeeze()
        row = torch.tensor([i for i in range(s.shape[1])]).to(device)
        
        if num_row >= num_col:
            indices = torch.stack((col, row), dim=0).to(device)
            if not self.training:
                cols_10 = (-s).argKmin(K=10,dim=2).squeeze(0).t() # 10 x N_t
        else:
            indices = torch.stack((row, col), dim=0).to(device)
            if not self.training:
                cols_10 = (-s).argKmin(K=10,dim=2).squeeze(0) # N_s x 10
        values = torch.ones(len(row)).to(device)
            
        return torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.shape[1],sims.shape[2]], device=device), cols_10 if not self.training else None


class Sinkhorn_sparse_gumbel(nn.Module):
    """
    Gumbel Sinkhorn Layer turns the input matrix into a bi-stochastic matrix.
    See details in `"Mena et al. Learning Latent Permutations with Gumbel-Sinkhorn Networks. ICLR 2018"
    <https://arxiv.org/abs/1802.08665>`_

    :param max_iter: maximum iterations (default: ``10``)
    :param tau: the hyper parameter :math:`\tau` controlling the temperature (default: ``1``)
    :param epsilon: a small number for numerical stability (default: ``1e-4``)
    :param batched_operation: apply batched_operation for better efficiency (but may cause issues for back-propagation,
     default: ``False``)
    """
    def __init__(self, max_iter=10, tau=1, epsilon=1e-4) -> None:
        super(Sinkhorn_sparse_gumbel, self).__init__()
        self.max_iter = max_iter
    
    def forward(self, sims: torch.Tensor, batch_size=512):
        def sample_gumbel(t_like, eps=1e-20):
            """
                randomly sample standard gumbel variables
            """
            u = torch.empty_like(t_like).uniform_()
            return -torch.log(-torch.log(u + eps) + eps)
        
        s = torch.exp(sims*50)
        s = s + sample_gumbel(s)
        num_row, num_col = sims.shape
        device = sims.device

        if num_row > num_col:
            s = s.T
        for k in range(self.max_iter):
            row_slice = []
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size]
                s_slice = s_slice / torch.sum(s_slice, dim=1, keepdim=True)
                row_slice.append(s_slice)
            s = torch.cat(row_slice, dim=0).T.to(device)
            
        # assert s.shape == sims.shape, 'the num of iteration must be even.'
        row = torch.tensor([i for i in range(s.size(0))]).to(device)
        cols_10 = []
        if not self.training:
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
        col = torch.argmax(s, dim=-1).to(device)

        assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
        if num_row > num_col:
            indices = torch.stack((col, row), dim=0).to(device)   
        else:
            indices = torch.stack((row, col), dim=0).to(device)     
        values = torch.ones(len(row)).to(device)
        return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10


class Sinkhorn_sparse_top2(nn.Module):
    def __init__(self, max_iter=10) -> None:
        super(Sinkhorn_sparse_top2, self).__init__()
        self.max_iter = max_iter
    
    def forward(self, sims, batch_size=512):
        s = torch.exp(sims*50)
        num_row, num_col = sims.shape
        device = sims.device

        if num_row > num_col:
            s = s.T
        for k in range(self.max_iter):
            row_slice = []
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size]
                s_slice = s_slice / torch.sum(s_slice, dim=1, keepdim=True)
                row_slice.append(s_slice)
            s = torch.cat(row_slice, dim=0).T.to(device)
            
        # assert s.shape == sims.shape, 'the num of iteration must be even.'
        row = torch.tensor([i for i in range(s.size(0))]).to(device)
        cols_10 = []
        if not self.training:
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
        # col = torch.argmax(s, dim=-1).to(device)
        _, indices = torch.topk(s, k=2, dim=-1)
        col = indices[:, 0].to(device)
        col_2 = indices[:, 1].to(device)

        assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
        if num_row > num_col:
            indices = torch.stack((col, row), dim=0).to(device)   
            indices_2 = torch.stack((col_2, row), dim=0).to(device)
        else:
            indices = torch.stack((row, col), dim=0).to(device)    
            indices_2 = torch.stack((row, col_2), dim=0).to(device) 
        values = torch.ones(len(row)).to(device)
        return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), \
            cols_10.T if num_row > num_col and not self.training else cols_10, \
            torch.sparse_coo_tensor(indices=indices_2, values=values, size=[sims.size(0), sims.size(1)], device=device)
            
class Sinkhorn_sparse_epsilon(nn.Module):
    def __init__(self, max_iter=10, epsilon=50) -> None:
        super(Sinkhorn_sparse_epsilon, self).__init__()
        self.max_iter = max_iter
        self.epsilon = epsilon
    
    def forward(self, sims, batch_size=128):
        
        # s = torch.exp((sims-sims.min(dim=-1, keepdim=True).values) / (sims.max(dim=-1, keepdim=True).values - sims.min(dim=-1, keepdim=True).values)* self.epsilon)
        s = torch.exp(sims * self.epsilon)
        num_row, num_col = sims.shape
        device = sims.device

        if num_row > num_col:
            s = s.T
        for k in range(self.max_iter):
            row_slice = []
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size]
                s_slice = s_slice  / torch.sum(s_slice, dim=1, keepdim=True)
                # s[slice * batch_size: (slice+1) * batch_size] = s_slice
                row_slice.append(s_slice)
            # s = s.transpose(0,1)
            s = torch.cat(row_slice, dim=0).T.to(device)

        # assert s.shape == sims.shape, 'the num of iteration must be even.'
        row = torch.tensor([i for i in range(s.size(0))]).to(device)
        cols_10 = []
        # col = torch.argmax(s, dim=-1).to(device)

        if not self.training:
            for slice in range(s.size(0) // batch_size + 1):
                s_slice = s[slice * batch_size: (slice+1) * batch_size].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
        # else:
        #     mask = self.get_rid_of_duplicate_part(col, s)
        #     row = row[mask]
        #     col = col[mask]
        # col = self.binary(s)
        col = self.get_rid_of_duplicate_cross(s)
        
        # from collections import Counter
        # import numpy as np
        # col_indices = col.view(-1).cpu().tolist()
        # counter = Counter(col_indices)
        # duplicate_values = [count for (value, count) in counter.items() if count > 1]
        # print(np.sum(duplicate_values))

        # # get rid of duplicates
        # # col = self.get_rid_of_duplicate(col, s)
        # col = self.get_rid_of_duplicate_binary_mask(col, s)
        # col_indices = col.view(-1).cpu().tolist()
        # counter = Counter(col_indices)
        # duplicate_values = [count for (value, count) in counter.items() if count > 1]
        # print(np.sum(duplicate_values))
        


        # if find_duplicates:
        #     from collections import Counter
        #     import numpy as np

        #     col_indices = col.view(-1).cpu().tolist()
        #     counter = Counter(col_indices)
        #     duplicate_values = [value for (value, count) in counter.items() if count > 1]

        #     duplicate_indices = [index for target in duplicate_values for index, value in enumerate(col_indices) if value == target]
            
        #     with open("topk_value.txt", "a") as log_file:
        #         np.savetxt(log_file, torch.topk(s[duplicate_indices], k=5)[0].cpu())
        #     with open("topk_indices.txt", "a") as log_file:
        #         np.savetxt(log_file, torch.topk(s[duplicate_indices], k=5)[1].cpu())

        assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
        if num_row > num_col:
            indices = torch.stack((col, row), dim=0).to(device)   
        else:
            indices = torch.stack((row, col), dim=0).to(device)     
        values = torch.ones(len(row)).to(device)
        return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10

    def forward_log(self, sims):
        sims = sims * self.max_iter
        num_row, num_col = sims.shape
        device = sims.device

        if num_row >= num_col:
            sims = sims.t()
        
        for _ in range(self.max_iter):
            s = s - s.logsumexp(dim=2).unsqueeze(-1)
            s = s - s.logsumexp(dim=1)
        
    def get_rid_of_duplicate_top2(self, col, sims):
        r"""
        col: torch.tensor
        """
        # judge if there is duplicate elements in col
        unique_tensor, inverse_indices = torch.unique(col, return_inverse=True)
        indices = torch.nonzero(torch.bincount(inverse_indices) > 1, as_tuple=False).squeeze()
        duplicate_values = unique_tensor[indices]
        original_indices = torch.nonzero(inverse_indices == indices[:, None], as_tuple=False)[:, 1]
        duplicate_nums = (inverse_indices == indices[:, None]).sum(dim=-1)
        duplicate_cou_nums = torch.cumsum(duplicate_nums, dim=0)
        # print(original_indices)
        duplicate_tensors = torch.split(sims[original_indices], duplicate_nums.tolist(), dim=0)

        for i, tensor in enumerate(duplicate_tensors):
            top1_indice = torch.argmax(tensor[:, duplicate_values[i]])
            _, top2_indice = torch.topk(tensor, k=2)
            top2_indice[:,1][top1_indice] = duplicate_values[i]

            if i ==0:
                col[original_indices[:duplicate_cou_nums[i]]] = top2_indice[:, 1]
            else:
                col[original_indices[duplicate_cou_nums[i-1]: duplicate_cou_nums[i]]] = top2_indice[:, 1]

        return col

    def get_rid_of_duplicate_binary(self, col, sims):
        r"""
        col: torch.tensor
        """
        # judge if there is duplicate elements in col
        unique_tensor, inverse_indices = torch.unique(col, return_inverse=True)
        indices = torch.nonzero(torch.bincount(inverse_indices) > 1, as_tuple=False).squeeze()
        duplicate_values = unique_tensor[indices]
        original_indices = torch.nonzero(inverse_indices == indices[:, None], as_tuple=False)[:, 1]
        duplicate_nums = (inverse_indices == indices[:, None]).sum(dim=-1)
        duplicate_cou_nums = torch.cumsum(duplicate_nums, dim=0)
        duplicate_sims = sims[original_indices]

        # binary()
        for _ in range(len(original_indices)):
            index = duplicate_sims.argmax()
            rowindex = torch.div(index, sims.shape[1], rounding_mode="floor")
            colindex = index % sims.shape[1]
            col[original_indices[rowindex]] = colindex
            duplicate_sims[rowindex, :sims.shape[1]] = 0
            duplicate_sims[:len(original_indices), colindex] = 0
        return col

    def get_rid_of_duplicate_binary_mask(self, col, sims):
        r"""
        col: torch.tensor
        """
        # judge if there is duplicate elements in col
        unique_tensor, inverse_indices = torch.unique(col, return_inverse=True)
        indices = torch.nonzero(torch.bincount(inverse_indices) > 1, as_tuple=False).squeeze()
        duplicate_values = unique_tensor[indices]
        original_indices = torch.nonzero(inverse_indices == indices[:, None], as_tuple=False)[:, 1]
        duplicate_nums = (inverse_indices == indices[:, None]).sum(dim=-1)
        duplicate_cou_nums = torch.cumsum(duplicate_nums, dim=0)
        duplicate_sims = sims[original_indices]   

        # 给没有重复的出现过的col索引对应的列置为 0  
        col_unit_s = torch.nonzero(torch.bincount(inverse_indices) == 1, as_tuple=False)
        col_zero_s = torch.nonzero(inverse_indices == col_unit_s, as_tuple=False)[:, 1]
        zero_s = torch.zeros(len(original_indices), len(col_zero_s)).to(col.device)
        duplicate_sims = duplicate_sims.scatter_(dim=1, index=col[col_zero_s].repeat(len(original_indices), 1), src=zero_s)

        for _ in range(len(original_indices)):
            index = duplicate_sims.argmax()
            rowindex = torch.div(index, sims.shape[1], rounding_mode="floor")
            colindex = index % sims.shape[1]
            col[original_indices[rowindex]] = colindex
            duplicate_sims[rowindex, :sims.shape[1]] = 0
            duplicate_sims[:len(original_indices), colindex] = 0
        return col

    def binary(self, sims):
        col = torch.full((sims.shape[0],), -1).to(sims.device)
        for _ in range(sims.shape[0]):
            index = sims.argmax()
            rowindex = torch.div(index, sims.shape[1], rounding_mode="floor")
            colindex = index % sims.shape[1]
            col[rowindex] = colindex
            sims[rowindex, :] = 0
            sims[:, colindex] = 0
        return col

    def get_rid_of_duplicate_part(self, col, sims):
        # judge if there is duplicate elements in col
        mask = torch.full_like(col, 1).bool().to(col.device)
        unique_tensor, inverse_indices = torch.unique(col, return_inverse=True)
        indices = torch.nonzero(torch.bincount(inverse_indices) > 1, as_tuple=False).squeeze()
        duplicate_values = unique_tensor[indices]
        original_indices = torch.nonzero(inverse_indices == indices[:, None], as_tuple=False)[:, 1]
        duplicate_nums = (inverse_indices == indices[:, None]).sum(dim=-1)
        duplicate_cou_nums = torch.cumsum(duplicate_nums, dim=0)
        duplicate_tensors = torch.split(sims[original_indices], duplicate_nums.tolist(), dim=0)

        for i, tensor in enumerate(duplicate_tensors):
            top1_indice = torch.argmax(tensor[:, duplicate_values[i]])
            tmp_mask = torch.full_like(tensor[:, duplicate_values[i]], 0).bool().to(col.device)
            tmp_mask[top1_indice] = True
            if i ==0:
                mask[original_indices[:duplicate_cou_nums[i]]] = tmp_mask
            else:
                mask[original_indices[duplicate_cou_nums[i-1]: duplicate_cou_nums[i]]] = tmp_mask
        
        return mask
    
    def get_rid_of_duplicate_cross(self,sims):
        r"""sims.shape[0] < sims.shape[1]
        """
        col = torch.full((sims.shape[0], ), -1).to(sims.device)
        values, index = torch.topk(sims, k=2, dim=-1)
        conf_col = (values[:, 0] - values[:, 1]).to(sims.device) # confidence = top1 - top2
        row = torch.tensor([i for i in range(sims.shape[0])]).to(sims.device)
        indices = torch.stack((row, index[:, 0]), dim=0).to(sims.device)
        
        tmp1 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(sims.shape[0]).to(sims.device), \
                                       size=[sims.size(0), sims.size(1)], device=sims.device)
        conf_tmp1 = torch.sparse_coo_tensor(indices=indices, values=conf_col, \
                                       size=[sims.size(0), sims.size(1)], device=sims.device)
        
        
        values, index = torch.topk(sims, k=2, dim=0)
        conf_row = (values[0] - values[1]).to(sims.device)
        row = torch.tensor([i for i in range(sims.shape[1])]).to(sims.device)
        
        indices = torch.stack((index[0], row), dim=0).to(sims.device)

        tmp2 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(sims.shape[1]).to(sims.device), \
                                       size=[sims.size(0),sims.size(1)], device=sims.device)
        conf_tmp2 = torch.sparse_coo_tensor(indices=indices, values=conf_row, \
                                        size=[sims.size(0), sims.size(1)], device=sims.device)
        

        # select the maximize index that in src <--> tgt.
        indices = (tmp1+tmp2)._indices().T # nx2
        values = (tmp1+tmp2)._values()
        confi = (conf_tmp1+conf_tmp2)._values()
        index = torch.where(values == 2)[0]

        
        col[indices[index][:, 0]] = indices[index][:, 1]
        mask_row = torch.isin(indices[:, 0].clone(), indices[index][:, 0].clone())
        mask_col = torch.isin(indices[:, 1].clone(), indices[index][:, 1].clone())
        mask = ~(mask_row + mask_col)
        indices = indices[mask] # 第一列src, 第二列tgt. nx2
        values = values[mask]
        confi = confi[mask]

        # select other "argmaxs" according to the confi
        while len(confi) !=0: 
            index = torch.argmax(confi)
            col[indices[index][0]] = indices[index][1]
            mask_row = torch.isin(indices.T[0].clone(), indices[index][0].clone())
            mask_col = torch.isin(indices.T[1].clone(), indices[index][1].clone())
            indices = indices[~(mask_row+mask_col)]
            values = values[~(mask_row + mask_col)]
            confi = confi[~(mask_row + mask_col)]

        # select the not-assigned src and tgt through col.
        mask_row = torch.where(col== -1)[0]
        mask_col = torch.isin(torch.arange(sims.shape[1]).to(sims.device).clone(), col.clone())
        
        idx = (~mask_col).cumsum(dim=0) -1
        
        col_tmp = self.binary(sims[mask_row].T[~mask_col].T)
        
        for i in range(len(col_tmp)):
            col[mask_row[i]] = torch.where(idx == col_tmp[i])[0][0]
        return col

    
class Sinkhorn_sparse_rpcl(nn.Module):
    def __init__(self, max_iter=10, epsilon=50) -> None:
        super(Sinkhorn_sparse_rpcl, self).__init__()
        self.max_iter = max_iter
        self.epsilon = epsilon
            
    def forward(self, sims):
        s = torch.exp(sims * self.epsilon)
        num_row, num_col = sims.shape
        device = sims.device

        if num_row > num_col:
            s = s.T
        

        for k in range(self.max_iter):
            s = s / torch.sum(s, dim=1, keepdim=True)
            s = s.transpose(0, 1)
        
        
        row = torch.tensor([i for i in range(s.size(0))]).to(device)
        
        cols_10 = []
        if not self.training:
            for slice in range(s.size(0) // 512 + 1):
                s_slice = s[slice * 512: (slice+1) * 512].cpu()
                col_10 = torch.argsort(-s_slice, dim=-1)[:, :10]
                cols_10.append(col_10)
            cols_10 = torch.cat(cols_10, dim=0).to(device)
        
        col = self.binary(s)
        # col = self.get_rid_of_duplicate_cross(s)
        # col = self.get_rid_of_duplicate_multi_cross(s)
        # rival = self.get_rival_max_except_label(s, col, num_row, num_col)

        assert len(row) == len(col), 'the shape of the pseudo label which generated from sinkhorn is wrong.'
        if num_row > num_col:
            indices = torch.stack((col, row), dim=0).to(device)
        else:
            indices = torch.stack((row, col), dim=0).to(device)  
        values = torch.ones(len(row)).to(device)
        # return torch.sparse_coo_tensor(indices=rival, values=torch.ones(rival.shape[1]).to(device), size=[sims.size(0), sims.size(1)], device=device),\
        #     torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10
        return s, torch.sparse_coo_tensor(indices=indices, values=values, size=[sims.size(0),sims.size(1)], device=device), cols_10.T if num_row > num_col and not self.training else cols_10
        

    def binary(sel, sims):
        col = torch.full((sims.shape[0],), -1).to(sims.device)
        for _ in range(sims.shape[0]):
            index = sims.argmax()
            rowindex = torch.div(index, sims.shape[1], rounding_mode="floor")
            colindex = index % sims.shape[1]
            col[rowindex] = colindex
            sims[rowindex, :] = 0
            sims[:, colindex] = 0
        return col

    def get_rid_of_duplicate_cross(self, sims):
        r"""sims.shape[0] < sims.shape[1]
        """
        col = torch.full((sims.shape[0], ), -1).to(sims.device)
        values, index = torch.topk(sims, k=2, dim=-1)
        conf_col = (values[:, 0] - values[:, 1]).to(sims.device) # confidence = top1 - top2
        row = torch.tensor([i for i in range(sims.shape[0])]).to(sims.device)
        indices = torch.stack((row, index[:, 0]), dim=0).to(sims.device)
        
        tmp1 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(sims.shape[0]).to(sims.device), \
                                       size=[sims.size(0), sims.size(1)], device=sims.device)
        conf_tmp1 = torch.sparse_coo_tensor(indices=indices, values=conf_col, \
                                       size=[sims.size(0), sims.size(1)], device=sims.device)
        
        
        values, index = torch.topk(sims, k=2, dim=0)
        conf_row = (values[0] - values[1]).to(sims.device)
        row = torch.tensor([i for i in range(sims.shape[1])]).to(sims.device)
        
        indices = torch.stack((index[0], row), dim=0).to(sims.device)

        tmp2 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(sims.shape[1]).to(sims.device), \
                                       size=[sims.size(0),sims.size(1)], device=sims.device)
        conf_tmp2 = torch.sparse_coo_tensor(indices=indices, values=conf_row, \
                                        size=[sims.size(0), sims.size(1)], device=sims.device)
        

        # select the maximize index that in src <--> tgt.
        indices = (tmp1+tmp2)._indices().T # nx2
        values = (tmp1+tmp2)._values()
        confi = (conf_tmp1+conf_tmp2)._values()
        index = torch.where(values == 2)[0]

        
        col[indices[index][:, 0]] = indices[index][:, 1]
        mask_row = torch.isin(indices[:, 0].clone(), indices[index][:, 0].clone())
        mask_col = torch.isin(indices[:, 1].clone(), indices[index][:, 1].clone())
        mask = ~(mask_row + mask_col)
        indices = indices[mask] # 第一列src, 第二列tgt. nx2
        values = values[mask]
        confi = confi[mask]

        # select other "argmaxs" according to the confi
        while len(confi) !=0: 
            index = torch.argmax(confi)
            col[indices[index][0]] = indices[index][1]
            mask_row = torch.isin(indices.T[0].clone(), indices[index][0].clone())
            mask_col = torch.isin(indices.T[1].clone(), indices[index][1].clone())
            indices = indices[~(mask_row+mask_col)]
            values = values[~(mask_row + mask_col)]
            confi = confi[~(mask_row + mask_col)]

        # select the not-assigned src and tgt through col.
        mask_row = torch.where(col== -1)[0]
        mask_col = torch.isin(torch.arange(sims.shape[1]).to(sims.device).clone(), col.clone())
        
        idx = (~mask_col).cumsum(dim=0) -1
        
        col_tmp = self.binary(sims[mask_row].T[~mask_col].T)
        
        for i in range(len(col_tmp)):
            col[mask_row[i]] = torch.where(idx == col_tmp[i])[0][0]
        return col

    def get_rid_of_duplicate_multi_cross(self, sims):
        s = sims
        col = torch.full((sims.shape[0], ), -1).to(sims.device)
        rest_col = torch.arange(0, sims.shape[1]).to(sims.device)
        rest_row = torch.arange(0, sims.shape[0]).to(sims.device)
        iter_num = 0
        while s.shape[0] > 1:
            iter_num += 1
            col_tmp = torch.full((s.shape[0], ), -1).to(sims.device)

            values, index = torch.topk(s, k=2, dim=-1)
            conf_col = (values[:, 0] - values[:, 1]).to(sims.device)
            row = torch.tensor([i for i in range(s.shape[0])]).to(sims.device)
            indices = torch.stack((row, index[:, 0]), dim=0).to(sims.device)

            tmp1 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(s.shape[0]).to(sims.device), \
                                        size=[s.size(0), s.size(1)], device=sims.device)
            conf_tmp1 = torch.sparse_coo_tensor(indices=indices, values=conf_col, \
                                        size=[s.size(0), s.size(1)], device=sims.device)

            values, index = torch.topk(s, k=2, dim=0)
            conf_row = (values[0] - values[1]).to(sims.device)
            row = torch.tensor([i for i in range(s.shape[1])]).to(sims.device)
            indices = torch.stack((index[0], row), dim=0).to(sims.device)

            tmp2 = torch.sparse_coo_tensor(indices=indices, values=torch.ones(s.shape[1]).to(sims.device), \
                                        size=[s.size(0),s.size(1)], device=sims.device)
            conf_tmp2 = torch.sparse_coo_tensor(indices=indices, values=conf_row, \
                                        size=[s.size(0), s.size(1)], device=sims.device)
        
            # select the maximize index that in src <--> tgt.
            indices = (tmp1 + tmp2)._indices().T # nx2
            values = (tmp1 + tmp2)._values()
            confi = (conf_tmp1 + conf_tmp2)._values()
            index = torch.where(values == 2)[0]
            
            col_tmp[indices[index][:, 0]] = indices[index][:, 1]
            
            # mask -> smaller
            mask_row = torch.isin(indices[:, 0].clone(), indices[index][:, 0].clone())
            mask_col = torch.isin(indices[:, 1].clone(), indices[index][:, 1].clone())
            mask = ~(mask_row + mask_col)
            indices = indices[mask] # 第一列src, 第二列tgt. nx2
            values = values[mask]
            confi = confi[mask]

            # select other "argmaxs" according to the confi
            while len(confi) !=0: 
                index = torch.argmax(confi)
                col_tmp[indices[index][0]] = indices[index][1]
                mask_row = torch.isin(indices.T[0].clone(), indices[index][0].clone())
                mask_col = torch.isin(indices.T[1].clone(), indices[index][1].clone())
                indices = indices[~(mask_row+mask_col)]
                values = values[~(mask_row + mask_col)]
                confi = confi[~(mask_row + mask_col)]
            
            # map from col_tmp to col, row_tmp tp row
            # tmp = torch.gather(input=rest_col, dim=0, index=col_tmp)
            # col = torch.scatter(input=col, dim=0, index=rest_row, src=tmp)

            # for i in torch.where(col_tmp > -1)[0]:
            #     col[rest_row[i]] = rest_col[col_tmp[i]]
            mask = col_tmp > -1
            indices = rest_row[mask]
            col = col.scatter_(dim=0, index=indices, src=rest_col[col_tmp[mask]])
            

            # mask-->smaller
            # select the not-assigned src and tgt through col.
            rest_row = torch.where(col == -1)[0]
            rest_col = ~(torch.isin(torch.arange(sims.shape[1]).to(sims.device).clone(), col.clone()))
            rest_col = torch.nonzero(rest_col).squeeze()
        
            s = sims[rest_row].T[rest_col].T
            
        if s.shape[0] == 1:
            col[rest_row] = rest_col[torch.argmax(s, dim=-1)]
        return col

    def get_rival_max_except_label(self, sims, col, num_row, num_col):
        r"""
        select the rival as the maximize but not the label.
        """
        col_rival = torch.argmax(sims, dim=-1)
        index = torch.where(~torch.eq(col_rival, col))[0]
        if num_row > num_col:
            rival = torch.stack((col_rival[index], index), dim=0).to(sims.device)
        else:
            rival = torch.stack((index, col_rival[index]), dim=0).to(sims.device)
        return rival
    
        

        
        