import torch

def hit_at_1_sparse(pmat_pred, test_y, num_row, num_col):
    """
    :param: pmat_pred: torch.sparse_coo_tensor([2, min(num_src_nodes, num_tgt_nodes)], size = (num_src_nodes, num_tgt_nodes))
    :param: test_y: [2, num_test_nodes], ground truth sparse matrix.
    """
    device = pmat_pred.device
    if num_row >= num_col:
        col_index = test_y[1]
        pred_row = pmat_pred._indices().transpose(0,1)[col_index][:, 0].to(device)
        acc = (pred_row == test_y[0]).sum() / torch.tensor(test_y.size(1)).to(device)
    else:
        row_index = test_y[0]
        pred_col = pmat_pred._indices().transpose(0, 1)[row_index][:, 1].to(device)
        acc = (pred_col == test_y[1]).sum() / torch.tensor(test_y.size(1)).to(device)
    
    
    return acc

def hit_at_10_sparse(index_10_pred, test_y, num_row, num_col):
    """
    :param: index_10_pred: torch.tensor([num_row or num_col, 10])
    :param: test_y: [2, num_test_nodes], ground truth sparse matrix.
    """
    if num_row >= num_col:
        col_index = test_y[1]
        hit10 = torch.sum(torch.eq(index_10_pred.transpose(0,1)[col_index], test_y[0].unsqueeze(dim=1).expand(-1, 10))) /torch.tensor(test_y.size(1))
    else:
        row_index = test_y[0]
        index_10_pred_row = index_10_pred[row_index]
        hit10 = torch.sum(torch.eq(index_10_pred_row, test_y[1].unsqueeze(dim=1).expand(-1, 10))) /torch.tensor(test_y.size(1))

    return hit10

def hit_at_5_sparse(index_5_pred, test_y, num_row, num_col):
    """
    :param: index_10_pred: torch.tensor([num_row or num_col, 5])
    :param: test_y: [2, num_test_nodes], ground truth sparse matrix.
    """    
    if num_row >= num_col:
        col_index = test_y[1]
        hit5 = torch.sum(torch.eq(index_5_pred.transpose(0,1)[col_index], test_y[0].unsqueeze(dim=1).expand(-1, 5))) /torch.tensor(test_y.size(1))
    else:
        row_index = test_y[0]
        index_10_pred_row = index_5_pred[row_index]
        hit5 = torch.sum(torch.eq(index_10_pred_row, test_y[1].unsqueeze(dim=1).expand(-1, 5))) /torch.tensor(test_y.size(1))
    return hit5

def objective_score(pmat_pred, affmtx):
    obj_score = torch.sum(affmtx[pmat_pred._indices()[0], pmat_pred._indices()[1]])
    return obj_score

def objective_score_diff(pmat_pred, pmat_gt, affmtx, num_row, num_col):
    device = pmat_pred.device
    if num_row >= num_col:
        col_index = pmat_gt[1]
        pred_row = pmat_pred._indices().transpose(0,1)[col_index][:, 0].to(device)
        diff_row = torch.nonzero(~(pred_row == pmat_gt[0])).view(-1)
        print(affmtx[pred_row[diff_row], col_index[diff_row]])
        print(affmtx[pmat_gt[0][diff_row], col_index[diff_row]])
        print(affmtx[pred_row[diff_row], col_index[diff_row]].sum() - affmtx[pmat_gt[0][diff_row], col_index[diff_row]].sum())

    else: 
        row_index = pmat_gt[0]
        pred_col = pmat_pred._indices().transpose(0,1)[row_index][:, 1].to(device)
        diff = torch.nonzero(~(pred_col == pmat_gt[1]))
