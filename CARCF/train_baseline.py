import os
import os.path as osp
from pathlib import Path
from datetime import datetime
import time

import xlwt
from tensorboardX import SummaryWriter


import torch
import torch.optim as optim
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.data as Data
from torch_geometric.loader import DataLoader
from torch.cuda.amp import autocast as autocast
from yaml import parse
from parallel.data_parallel import DataParallel
from data.DBP15K_SEU import DBP15K
# from data.DBP15K_ssl import DBP15K, SumEmbedding, DBP15K_LaBSE
# from data.DBP15K_SEU_TRI import DBP15K
# from data.DBP15K_labse import DBP15K_LaBSE
from data.DWY100K_ssl import DWY100K, SumEmbedding
from utils.model_sl import load_model, save_model
from utils.evaluation_metric import hit_at_1_sparse, hit_at_10_sparse, objective_score, objective_score_diff
from utils.hungarian import hungarian_sparse
from utils.dup_stdout_manager import DupStdoutFileManager
from utils.print_easydict import print_easydict
from utils.parse_args import parse_args
from utils.config import cfg

def train_eval_model(model,
                     pair, 
                     optimizer, 
                     data, 
                     tfboardwriter, 
                     start_epoch, 
                     num_epochs, 
                     xls_wb=None):
    print("Start training alignment . . . ")
    since = time.time()
    
    device = next(model.parameters()).device
    print('model on device: {}'.format(device))

    checkpoint_path = Path(cfg.OUTPUT_PATH, pair) / 'params'
    if not checkpoint_path.exists():
        checkpoint_path.mkdir(parents=True) # parents= True, 创建这个路径的任何缺失的父目录

    #  断点恢复
    model_path, optim_path = '', ''
    if start_epoch > 0:
        model_path = str(checkpoint_path / 'params_{:04}.pt'.format(start_epoch))
        optim_path = str(checkpoint_path / 'optim_{:04}.pt'.format(start_epoch))
    if len(cfg.PRETRAINED_PATH) > 0:
        model_path = cfg.PRETRAINED_PATH
    
    if len(model_path) > 0:
        print('Loadding model from {}'.format(model_path))
        load_model(model, model_path, strict=False)
    if len(optim_path) > 0:
        print('Loading optimizer state from {}'.format(optim_path))
        optimizer.load_state_dict(torch.load(optim_path))
    # lr_decay.
    # scheduler = optim.lr_scheduler.MultiStepLR(optimizer,
    #                                            milestones=cfg.TRAIN.LR_STEP,
    #                                            gamma=cfg.TRAIN.LR_DECAY,
    #                                            last_epoch=cfg.TRAIN.START_EPOCH - 1) # 按照设定的间隔调整学习率,其中gamma为倍数
    from torch.cuda.amp import GradScaler
    scaler = GradScaler()
    for epoch in range(start_epoch, num_epochs):
        
        model.train() # Set model to training mode
        running_since = time.time()
        
        optimizer.zero_grad()
        data = data.to(device)
        
        with torch.set_grad_enabled(True):
            ###############################
            # original + Glove embeddings + w
            ###############################
            
            with autocast():
                _, pred_m, pred_permutation_m,pred_permutation_m_sparse, _ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
                pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
                
                # loss = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(pred_ns)
                # loss = F.mse_loss(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(pred_ns)
                # pred_softmax_m = pred_softmax_m[data.gt_y[1], data.gt_y[0]]
                # loss = torch.sum(-torch.log(pred_softmax_m)) / torch.tensor(pred_ns)
                loss = F.cross_entropy(pred_m.T, pred_permutation_m_sparse._indices()[0], reduction='sum') / torch.tensor(pred_ns)
            # loss = torch.sum(-torch.log(pred_softmax_m[pred_permutation_m_sparse._indices()[0], pred_permutation_m_sparse._indices()[1]])) / torch.tensor(pred_ns)
            # # # orginal + large num_nodes
            # # Kmax_index, tmp_probability, binary_m, _ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
            # # loss = model.loss(Kmax_index, tmp_probability, binary_m, data.x1.size(0), data.x2.size(0))
            
            # # ###########
            # # supervised with tango mixup
            # # ###########
            # lam = 0.4 
            # # pred_sinkhorn_m, _, _, _, _, mixed_affs, perm  = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, data.gt_y, norm=True, lam=lam)
            # # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # # pred_sinkhorn_m = pred_sinkhorn_m[data.gt_y[1], data.gt_y[0]]
            # # loss_old = torch.sum(-torch.log(pred_sinkhorn_m)) / torch.tensor(pred_ns)
            # # loss_mixed = lam * F.cross_entropy(mixed_affs, torch.arange(0, mixed_affs.shape[0]).to(device)) + (1-lam) * F.cross_entropy(mixed_affs, perm.to(device))
            # # mixed_affs = mixed_affs[data.gt_y[0], data.gt_y[0]]
            # # loss_mixed = lam * torch.sum(-torch.log(mixed_affs)) / torch.tensor(pred_ns) + (1-lam) * torch.sum(-torch.log(mixed_affs)) / torch.tensor(pred_ns)
            # # loss = loss_mixed
            # pred_softmax_m, _, _, mixed_affs, perm = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, data.gt_y, norm=True, lam=lam)
            # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # pred_softmax_m = pred_softmax_m[data.gt_y[0], data.gt_y[1]]
            # loss = torch.sum(-torch.log(pred_softmax_m)) / torch.tensor(pred_ns)
            # # loss_mixed = lam * torch.sum(-torch.log(mixed_affs[data.gt_y[0], data.gt_y[0]])) / torch.tensor(len(data.gt_y[0])) + (1-lam) * torch.sum(-torch.log(mixed_affs[torch.arange(0, mixed_affs.shape[0]), perm][data.gt_y[0]])) / torch.tensor(len(data.gt_y[0]))
            # # loss = loss_mixed + loss_old


            # # consistency
            # pred_softmax_m, pred_permutation_m, cross_softmax_m = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, data.train_y)
            
            # ground_truth_train_m = generate_masked_y(data.train_y).to(device) # dim = 3

            # loss_perm_unsup = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # # loss_perm_sup = F.binary_cross_entropy(pred_gt_softmax_m, ground_truth_train_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # loss_consistency = F.cross_entropy(pred_softmax_m, cross_softmax_m, reduction = 'mean')
            # loss = loss_perm_unsup + loss_consistency

            # # mix-up
            # lam = Beta(torch.tensor(0.4), torch.tensor(0.4)).sample()
            # z_s, z_t, z_mixed, pred_softmax_m, pred_permutation_m = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, lam)
            
            # loss_perm_unsup = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # # loss_mix_gcl = gcl_criterion(h1=z_s, h2=z_mixed, negative_samples=32) * (1-lam) + gcl_criterion(h1=z_t, h2=z_mixed, negative_samples=32) * lam
            # # loss_mix_gcl = F.l1_loss(gcl_criterion(h1=z_s, h2=z_mixed, negative_samples=32) * (1-lam), gcl_criterion(h1=z_t, h2=z_mixed, negative_samples=32) * lam)
            # loss_mix_gcl = torch.tensor(0)
            # loss = loss_perm_unsup + 0.1 * loss_mix_gcl

            # loss.backward()
            # optimizer.step()
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            if epoch % cfg.STATISTIC_STEP == 0:
                running_speed = cfg.STATISTIC_STEP / (time.time() - running_since)
                print('Epoch {:<4} {:>4.2f}sample/s Loss={:<8.4f}'.format(epoch, running_speed, loss.item()))
                running_since = time.time()

                # loss
                loss_dict = dict()
                # loss_dict['loss_sup'] = loss_perm_sup.item()
                loss_dict['loss_perm'] = loss.item()
                # loss_dict['loss_consistency'] = loss_consistency.item()
                # loss_dict['loss_mix_gcl'] = loss_mix_gcl.item()
                tfboardwriter.add_scalars('loss', loss_dict, epoch)

                # pred_permutation_m = hungarian(pred_softmax_m, torch.tensor([data.train_y.size(1)]), torch.tensor([data.train_y.size(1)]))

                # save model every statistic step.
                save_model(model, str(checkpoint_path / 'params_{:04}.pt'.format(epoch + 1)))
                torch.save(optimizer.state_dict(), str(checkpoint_path / 'optim_{:04}.pt'.format(epoch + 1)))

                # hits
                model.eval()
                # original 
                pred_softmax_m, pred_m, pred_permutation_m_dense, pred_permutation_m, pred_permuatation_m_10 = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
                # pred_softmax_m, pred_permutation_m, pred_permuatation_m_10, _, _ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, data.gt_y, norm=True, lam=lam)
                # pred_softmax_m, pred_permutation_m, cross_softmax_m = model(data.x1, data.edge_index1, None, None, data.x2,
                #     data.edge_index2, None, None, data.train_y)
                # z_s, z_t, z_mixed, pred_softmax_m, pred_permutation_m = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, lam)
                # pred_hung_m = hungarian_sparse(pred_softmax_m)
                # hits1_hun = hit_at_1_sparse(pred_hung_m, data.gt_y, data.x1.size(0), data.x2.size(0))
                # # orginal + large num nodes
                # _, _, pred_permutation_m, pred_permuatation_m_10 = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
                
                hits1 = hit_at_1_sparse(pred_permutation_m, data.gt_y, data.x1.size(0), data.x2.size(0))
                # hitsk = []
                # for k in range(10):
                #     if data.x1.size(0) > data.x2.size(0):
                #         indices = torch.stack((pred_permuatation_m_10[k], torch.arange(0, pred_permuatation_m_10.shape[1]).to(device)), dim=0)
                #     else:
                #         indices = torch.stack((torch.arange(0, pred_permuatation_m_10.shape[0]).to(device), pred_permuatation_m_10.T[k]), dim=0)
                #     pred_permuatation_m_k = torch.sparse_coo_tensor(indices=indices, values=torch.ones(pred_permuatation_m_10.shape[1]).to(device))
                #     hitk = hit_at_1_sparse(pred_permuatation_m_k, data.gt_y, data.x1.size(0), data.x2.size(0))
                #     hitsk.append(hitk)
                # print(hitsk)
                hits10 = hit_at_10_sparse(pred_permuatation_m_10, data.gt_y, data.x1.size(0), data.x2.size(0))
                hits_dict = dict()
                hits_dict['hits1'] = hits1.item()
                hits_dict['hits10'] = hits10.item()
                tfboardwriter.add_scalars('evaluating_acc', hits_dict, epoch)
                
                # obj_score = objective_score(pred_permutation_m, pred_m)
                # print(f'obj_score: {obj_score:.4f}')
                
                obj_score_diff = objective_score_diff(pred_permutation_m, data.gt_y, pred_m, data.x1.size(0), data.x2.size(0))
                

                print((f'{epoch:03d}: Loss: {loss:.4f},Hits@1: {hits1:.4f}, 'f'Hits@10: {hits10:.4f}'))
                # print((f'{epoch:03d}: Loss: {loss:.4f},Hits@1: {hits1:.4f}'))
                
                # from collections import Counter
                # import numpy as np

                # def find_duplicates(tensor):
                #     flat_tensor = tensor.view(-1).tolist()
                #     counter = Counter(flat_tensor)
                #     duplicate_values = [ count for count in counter.values() if count > 1]
                    
                #     return np.sum(duplicate_values)

                
                # print(find_duplicates(pred_permutation_m_sparse._indices()[0].detach().cpu()))
               
                # if epoch == 0: 
                #     from utils.histogram import histogram
                #     # # sup-setting
                #     # mask = torch.sparse_coo_tensor(indices=data.gt_y, values=torch.ones(len(data.gt_y[0])).to(device), size=(pred_softmax_m.shape[0], pred_softmax_m.shape[1])).bool().to_dense()
                #     # histogram(torch.min(pred_softmax_m).cpu().detach().numpy(), torch.max(pred_softmax_m).cpu().detach().numpy(), \
                #     #           pred_softmax_m[data.gt_y[0], data.gt_y[1]].flatten().reshape(-1).cpu().detach().numpy(), \
                #     #           pred_softmax_m[data.gt_y[0]][~mask[data.gt_y[0]]].reshape(len(data.gt_y[0]), -1)[torch.randperm(len(data.gt_y[0])), torch.randperm(int(pred_softmax_m.shape[1])-1)[:len(data.gt_y[0])]].reshape(-1).cpu().detach().numpy() \
                #     #           )
                #     # unsup
                #     # pred_mask = pred_permutation_m_dense.bool()
                #     # gt_mask = torch.sparse_coo_tensor(indices=data.gt_y, values=torch.ones(len(data.gt_y[0])).to(device), size=(pred_softmax_m.shape[0], pred_softmax_m.shape[1])).bool().to_dense()
                #     # histogram(torch.min(pred_softmax_m).cpu().detach().numpy(), torch.max(pred_softmax_m).cpu().detach().numpy(), \
                #     #         #   None,
                #     #           pred_softmax_m[pred_permutation_m._indices()[0].long(),pred_permutation_m._indices()[1].long()].flatten().reshape(-1).cpu().detach().numpy(),  \
                #     #           pred_softmax_m[~pred_mask].reshape(-1, pred_softmax_m.shape[1])[torch.randperm(int(pred_softmax_m.shape[0])-1)[:pred_softmax_m.shape[1]], torch.randperm(int(pred_softmax_m.shape[1]))].reshape(-1).cpu().detach().numpy(), \
                #     #         #   None,
                #     #           pred_softmax_m[data.gt_y[0], data.gt_y[1]].flatten().reshape(-1).cpu().detach().numpy(), \
                #     #           pred_softmax_m[data.gt_y[0]][~gt_mask[data.gt_y[0]]].reshape(len(data.gt_y[0]), -1)[torch.randperm(len(data.gt_y[0])), torch.randperm(int(pred_softmax_m.shape[1])-1)[:len(data.gt_y[0])]].reshape(-1).cpu().detach().numpy() \
                #     #         #   None,
                #     #          )
                #     # # unsup-test argmax 1 with argmax 2.
                #     # histogram(torch.min(pred_softmax_m).cpu().detach().numpy(), torch.max(pred_softmax_m).cpu().detach().numpy(), \
                #     #           pred_softmax_m[pred_permutation_m._indices()[0].long(), pred_permutation_m._indices()[1].long()].flatten().reshape(-1).cpu().detach().numpy(),  \
                #     #           pred_softmax_m[pred_permuatation_m_2._indices()[0].long(), pred_permuatation_m_2._indices()[1].long()].flatten().reshape(-1).cpu().detach().numpy(), \
                #     #           pred_softmax_m[data.gt_y[0], data.gt_y[1]].flatten().reshape(-1).cpu().detach().numpy(), \
                #     #         )
                #     # angle in perm_m.
                #     import math
                #     radian = torch.acos(pred_m)
                #     print(torch.mean(radian))
                #     print(torch.mean(radian[pred_permutation_m._indices()[0].long(), pred_permutation_m._indices()[1].long()]))
                #     angle = radian * 180 / math.pi
                #     histogram(torch.min(radian).cpu().detach().numpy(), torch.max(radian).cpu().detach().numpy(), \
                #               radian[pred_permutation_m._indices()[0].long(), pred_permutation_m._indices()[1].long()].flatten().reshape(-1).cpu().detach().numpy(),  \
                #             #   torch.max(radian, dim=-1).values.reshape(-1).cpu().detach().numpy(), \
                #               None, \
                #               radian[data.gt_y[0], data.gt_y[1]].flatten().reshape(-1).cpu().detach().numpy(), \
                #               None
                #     )

                #     exit()
                
        # scheduler.step()
    time_elapsed = time.time() - since
    print('Training complete in {:.0f}h {:.0f}m {:.0f}s'
          .format(time_elapsed // 3600, (time_elapsed // 60) % 60, time_elapsed % 60))

    return model

    
    
if __name__ == '__main__':
    args = parse_args('Entity Alignment')
    os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

    datasets = eval(cfg.DATASET_FULL_NAME)
    # DBP15K
    for pair in ['dbp_wd', 'dbp_yg']:
        print('*' * 20)
        print(pair)
        print('*' * 20)

        import importlib
        mod = importlib.import_module(cfg.MODULE)
        torch.manual_seed(cfg.RANDOM_SEED)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = mod.matching_sparse_sinkhorn_labse().to(device)
        # model = mod.matching_sparse_sinkhorn().to(device)
        
        # data = datasets(cfg.DATASET_PATH, pair, transform=SumEmbedding())[0]
        data = datasets(cfg.DATASET_PATH, pair)[0]
        optimizer = optim.Adam(model.parameters(), lr=cfg.TRAIN.LR)

        if not Path(cfg.OUTPUT_PATH, pair).exists():
            Path(cfg.OUTPUT_PATH, pair).mkdir(parents=True)

        now_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        tfboardwriter = SummaryWriter(logdir=str(Path(cfg.OUTPUT_PATH, pair) / 'tensorboard' / 'training_{}'.format(now_time)))

        with DupStdoutFileManager(str(Path(cfg.OUTPUT_PATH, pair) / ('train_log_' + now_time + '.log'))) as _:
            print_easydict(cfg)
            model = train_eval_model(model, pair, optimizer, data, tfboardwriter, start_epoch=cfg.TRAIN.START_EPOCH, num_epochs=cfg.TRAIN.NUM_EPOCHS, xls_wb=None)

