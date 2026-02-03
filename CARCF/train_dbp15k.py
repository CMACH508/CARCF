import os
import os.path as osp
from pathlib import Path
from datetime import datetime
import time
# from info_nce import InfoNCE
from numpy.random.mtrand import random, sample
import xlwt
from tensorboardX import SummaryWriter


import torch
import torch.optim as optim
import torch.nn as nn
from torch.distributions.beta import Beta
import torch.nn.functional as F
import torch.utils.data as Data
from torch_geometric.loader import DataLoader

from yaml import parse
from parallel.data_parallel import DataParallel
from data.DBP15K_SEU_OPT import DBP15K
from data.DWY100K_ssl import DWY100K, SumEmbedding
# from data.DBP15K_SEU import DBP15K
# from data.DBP15K_ssl import DBP15K, SumEmbedding

# from utils.contrast_model import DualBranchContrast, InfoNCE
from utils.dup_stdout_manager import DupStdoutFileManager
from utils.print_easydict import print_easydict
from utils.evaluation_metric import hit_at_1_sparse, hit_at_10_sparse
from utils.model_sl import load_model, save_model

from utils.parse_args import parse_args
from utils.config import cfg

def train_eval_model(model,
                     pair, 
                     optimizer, 
                     data, 
                     tfboardwriter, 
                     start_epoch, 
                     num_epochs, 
                     gcl_criterion=None):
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
    
    for epoch in range(start_epoch, num_epochs):
        
        model.train() # Set model to training mode
        running_since = time.time()
        
        optimizer.zero_grad()
        data = data.to(device)
        with torch.set_grad_enabled(True):
            # # original
            # pred_permutation_m, pred_permutation_m = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, data.train_y)
            # loss_perm_unsup = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # loss = loss_perm_unsup 
            # loss.backward()
            # optimizer.step()

            # # consistency
            # pred_softmax_m, pred_permutation_m, pred_permutation_m_sparse, _, pred_m, pseudo_pred_m = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
            # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # # loss_perm_unsup = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(pred_ns)
            # # loss_perm_unsup = F.mse_loss(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(pred_ns)
            # loss_perm_unsup = F.cross_entropy(pred_softmax_m, pred_permutation_m_sparse._indices()[1], reduction='sum') / torch.tensor(pred_ns)    
            # # loss_perm_sup = F.binary_cross_entropy(pred_gt_softmax_m, ground_truth_train_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # loss_consistency = F.mse_loss(pred_m, pseudo_pred_m, reduction = 'mean') / torch.tensor(pred_ns) 
            # loss = loss_consistency + loss_perm_unsup
            # loss.backward()
            # optimizer.step()

            # # mix-up-Yan
            # lam = 0.4
            # _, _, pred_permutation_m_sparse, _, mixed_softmax_m, mixed_perm  = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, norm=True, lam=lam)
            # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # loss_old = F.cross_entropy(mixed_softmax_m, pred_permutation_m_sparse._indices()[1], reduction='sum') / torch.tensor(pred_ns)
            # loss_new = F.cross_entropy(mixed_softmax_m[mixed_perm], pred_permutation_m_sparse._indices()[1], reduction='sum') / torch.tensor(pred_ns)

            # loss = loss_old * (1.0 - lam) + loss_new * lam

            # # mix-up-tango
            # lam = 0.4
            # pred_softmax_m, pred_permutation_m, pred_permutation_m_sparse, _, mixed_affs, perm = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, norm=True, lam=lam)
            # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # # loss_old = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            # loss_old = F.cross_entropy(pred_softmax_m.T, pred_permutation_m_sparse._indices()[0], reduction='sum') / torch.tensor(pred_ns)
            # loss_mixed = lam * F.cross_entropy(mixed_affs, torch.arange(0, mixed_affs.shape[0]).to(device)) + (1-lam) * F.cross_entropy(mixed_affs, perm.to(device))
            # if epoch > -1:
            #     loss = loss_old + 0.0001 * loss_mixed
            # else:
            #     loss =loss_mixed

            # # mix-up
            # lam = Beta(torch.tensor(0.15), torch.tensor(0.15)).sample()
            # z_s, z_t, z_mixed, pred_softmax_m, pred_permutation_m, _ , _ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, norm=True,lam=lam)
            
            # loss_perm_unsup = F.binary_cross_entropy(pred_softmax_m, pred_permutation_m, reduction = 'sum') / torch.tensor(data.x1.size(0))
            
            # loss_mix_gcl = gcl_criterion(h1=z_s, h2=z_mixed, negative_samples=32) * (1-lam) + gcl_criterion(h1=z_t, h2=z_mixed, negative_samples=32) * lam
            # loss_mix_gcl = F.l1_loss(gcl_criterion(h1=z_s, h2=z_mixed, negative_samples=32) * (1-lam), gcl_criterion(h1=z_t, h2=z_mixed, negative_samples=32) * lam)
            
            # loss = loss_mix_gcl

            # # RPCL
            # pred_softmax_m, pred_m, pred_permutation_m, pred_permutation_m_sparse, _, pred_permutation_2= model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
            # pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)
            # loss_old = F.cross_entropy(pred_m, pred_permutation_m_sparse._indices()[1], reduction='sum') / torch.tensor(pred_ns)
            # loss_rival = F.margin_ranking_loss(pred_softmax_m[pred_permutation_m_sparse._indices()[0], pred_permutation_m_sparse._indices()[1]], pred_softmax_m[pred_permutation_2._indices()[0], pred_permutation_2._indices()[1]], 5*torch.ones(pred_ns).to(device), margin=1e-3)
            
            # pos_mean = torch.mean(pred_softmax_m[pred_permutation_m_sparse._indices()[0], pred_permutation_m_sparse._indices()[1]])
            # # pos_var = torch.var(pred_softmax_m[pred_permutation_m_sparse._indices()[0], pred_permutation_m_sparse._indices()[1]])
            # pos_cov = torch.cov(pred_softmax_m[pred_permutation_m_sparse._indices()[0], pred_permutation_m_sparse._indices()[1]])
            
            # rival_mean = torch.mean(pred_softmax_m[pred_permutation_2._indices()[0], pred_permutation_2._indices()[1]])
            # rival_cov = torch.cov(pred_softmax_m[pred_permutation_2._indices()[0], pred_permutation_2._indices()[1]])
            # w_distance = torch.norm(torch.sqrt(pos_cov)-torch.sqrt(rival_cov), p='fro')

            # rival_var = torch.var(pred_softmax_m[pred_permutation_2._indices()[0], pred_permutation_2._indices()[1]])
            # print(pos_mean, pos_var, rival_mean, rival_var)
            # kl_divergence = torch.log(rival_var / pos_var) + (pos_var**2 + (pos_mean - rival_mean)**2)/(2 * rival_var**2) - 0.5
            # loss = loss_old + torch.norm(pos_mean-rival_mean, p=2) + w_distance
            # loss = loss_old + 1000 * loss_rival
            
            # rpcl
            cos_m, pred_m, pred_permutation_m,pred_permutation_m_sparse, _ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
            pred_ns = data.x1.size(0) if data.x1.size(0) < data.x2.size(0) else data.x2.size(0)

            loss = F.cross_entropy(pred_m.T, pred_permutation_m_sparse._indices()[0], reduction='sum') / torch.tensor(pred_ns)
             

            loss.backward()
            optimizer.step()

            if epoch % cfg.STATISTIC_STEP == 0:
                running_speed = cfg.STATISTIC_STEP / (time.time() - running_since)
                print('Epoch {:<4} {:>4.2f}sample/s Loss={:<8.4f}'.format(epoch, running_speed, loss.item()))
                running_since = time.time()

                # loss
                loss_dict = dict()
                # loss_dict['loss_sup'] = loss_perm_sup.item()

                loss_dict['loss_perm'] = loss.item()
                # loss_dict['loss_perm'] = loss_old.item()
                # loss_dict['loss_margin'] = loss_rival.item()
                # loss_dict['loss_mixed'] = loss_mixed.item()
                # loss_dict['loss_new'] = loss_new.item()
                # loss_dict['loss_consistency'] = loss_consistency.item()
                # loss_dict['loss_mix_gcl'] = loss_mix_gcl.item()
                tfboardwriter.add_scalars('loss', loss_dict, epoch)

                # pred_permutation_m = hungarian(pred_softmax_m, torch.tensor([data.train_y.size(1)]), torch.tensor([data.train_y.size(1)]))

                # save model every statistic step.
                save_model(model, str(checkpoint_path / 'params_{:04}.pt'.format(epoch + 1)))
                torch.save(optimizer.state_dict(), str(checkpoint_path / 'optim_{:04}.pt'.format(epoch + 1)))

                # hits
                model.eval()
                # pred_softmax_m, pred_permutation_m, cross_softmax_m = model(data.x1, data.edge_index1, None, None, data.x2,
                #     data.edge_index2, None, None, data.train_y)
                # _, _, _, pred_permutation_m, pred_permuatation_m_10,_ = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
                # _, _, pred_permutation_m,pred_permuatation_m_10, _,_  = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None, norm=True, lam=lam)
                pred_softmax_m, pred_m, pred_permutation_m_dense, pred_permutation_m, pred_permuatation_m_10 = model(data.x1, data.edge_index1, None, None, data.x2, data.edge_index2, None, None)
                hits1 = hit_at_1_sparse(pred_permutation_m,data.gt_y, data.x1.size(0), data.x2.size(0))
                hits10 = hit_at_10_sparse(pred_permuatation_m_10, data.gt_y, data.x1.size(0), data.x2.size(0))
                hits_dict = dict()
                hits_dict['hits1'] = hits1.item()
                hits_dict['hits10'] = hits10.item()
                tfboardwriter.add_scalars('evaluating_acc', hits_dict, epoch)
                
                print((f'{epoch:03d}: Loss: {loss:.4f}, Hits@1: {hits1:.4f}, 'f'Hits@10: {hits10:.4f}'))
                # print((f'{epoch:03d}: Loss: {loss:.4f},Hits@1: {hits1:.4f}'))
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
        # model = mod.matching_sparse_sinkhorn_consistency().to(device)
        # model = mod.matching_sparse_sinkhorn().to(device)
        model = mod.matching_sparse_sinkhorn_labse().to(device)

        # data = datasets(cfg.DATASET_PATH, pair)[0]
        data = datasets(cfg.DATASET_PATH, pair, transform=SumEmbedding())[0]
        # criterion = CrossEntropyloss_masked()
        optimizer = optim.Adam(model.parameters(), lr=cfg.TRAIN.LR)
        # model = DataParallel(model, device_ids=cfg.GPUS)

        # gcl_criterion = DualBranchContrast(loss=InfoNCE(tau=0.2), mode=cfg.TRAIN.LOSS_FUNC_MODE)
        
        if not Path(cfg.OUTPUT_PATH, pair).exists():
            Path(cfg.OUTPUT_PATH, pair).mkdir(parents=True)

        now_time = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        tfboardwriter = SummaryWriter(logdir=str(Path(cfg.OUTPUT_PATH, pair) / 'tensorboard' / 'training_{}'.format(now_time)))

        with DupStdoutFileManager(str(Path(cfg.OUTPUT_PATH, pair) / ('train_log_' + now_time + '.log'))) as _:
            print_easydict(cfg)
            model = train_eval_model(model, pair, optimizer, data, tfboardwriter, start_epoch=cfg.TRAIN.START_EPOCH, num_epochs=cfg.TRAIN.NUM_EPOCHS, gcl_criterion=None)

