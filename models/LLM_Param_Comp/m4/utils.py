import random
import time
import numpy as np
import torch
import torch.nn as nn
import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import TensorDataset, DataLoader
from pdb import set_trace as st
import matplotlib.pyplot as plt
import argparse


class TriangularCausalMask():
    def __init__(self, B, L, device="cpu"):
        mask_shape = [B, 1, L, L]
        with torch.no_grad():
            self._mask = torch.triu(torch.ones(mask_shape, dtype=torch.bool), diagonal=1).to(device)

    @property
    def mask(self):
        return self._mask


class ProbMask():
    def __init__(self, B, H, L, index, scores, device="cpu"):
        _mask = torch.ones(L, scores.shape[-1], dtype=torch.bool).to(device).triu(1)
        _mask_ex = _mask[None, None, :].expand(B, H, L, scores.shape[-1])
        indicator = _mask_ex[torch.arange(B)[:, None, None],
                    torch.arange(H)[None, :, None],
                    index, :].to(device)
        self._mask = indicator.view(scores.shape).to(device)

    @property
    def mask(self):
        return self._mask
    

def log_verbose(args, msg):
    print(msg)
    with open(os.path.join(args.save_dir, "log.txt"), "a") as f:
        f.write(msg + "\n")

def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_default_dtype(torch.float32)
    return None

def calc_metric(pred, y, stage = "train"):
    if(stage == "train"):
        MSE = torch.mean((pred - y)**2)
        MAE = torch.mean(torch.abs(pred - y))
    else:
        B, N, L = pred.shape
        pred = pred.reshape(-1, L)
        y = y.reshape(-1, L)
        MSE = torch.mean((pred - y)**2, dim = 0)
        MAE = torch.mean(torch.abs(pred - y), dim = 0)
    return MSE.detach().cpu().numpy(), MAE.detach().cpu().numpy()

def generate_dataset(X, num_timesteps_input, num_timesteps_output, inter_step, syn=False):
    X = X[:, :, :]
    
    if(not syn):
        X = X.numpy()
    indices = [(i, i + (num_timesteps_input + num_timesteps_output)) for i in \
        range(0, X.shape[2] - (num_timesteps_input + num_timesteps_output) + 1, inter_step)]

    features, target = [], []
    for i, j in indices:
        if not syn:
            features.append(X[:, :, i: i + num_timesteps_input].transpose((0, 2, 1)))
        else:
            features.append(X[:,:,i:i+num_timesteps_input].permute(0,2,1))
        target.append(X[:, 0, i + num_timesteps_input: j])
    if not syn:
        x = torch.from_numpy(np.array(features)).float()
        y = torch.from_numpy(np.array(target)).float()
    else:
        x = torch.stack(features, dim=0)
        y = torch.stack(target, dim=0)
    return x, y

def get_TS(args, flag):
    dataset = args.dataset
    if flag == 'syn':
        df_raw = pd.read_csv(f'./dataset/syn/{dataset}.csv')
        cols_data = df_raw.columns[1:]
        df_data = df_raw[cols_data]
        data = df_data.values
        return torch.tensor(data).float().t()

    df_raw = pd.read_csv(f'./dataset/{dataset}.csv')
    type_map = {'train': 0, 'val': 1, 'test': 2}
    scaler = StandardScaler()
    set_type = type_map[flag]

    if 'ETTh' in dataset:
        num_train = 12 * 30 * 24
        num_vali = 4 * 30 * 24
        border1s = [0, num_train - args.seq_len, num_train + num_vali - args.seq_len]
        border2s = [num_train, num_train + num_vali, 12 * 30 * 24 + 8 * 30 * 24]
    elif 'ETTm' in dataset:
        num_train = 12 * 30 * 24 * 4
        num_vali = 4 * 30 * 24 * 4
        border1s = [0, num_train - args.seq_len, num_train + num_vali - args.seq_len]
        border2s = [num_train, num_train + num_vali, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
    else:
        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - args.seq_len, len(df_raw) - num_test - args.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]

        
    border1 = border1s[set_type]
    border2 = border2s[set_type]
        
    cols_data = df_raw.columns[1:]
    df_data = df_raw[cols_data]

    train_data = df_data[border1s[0]:border2s[0]]
    scaler.fit(train_data.values)
    data = scaler.transform(df_data.values)

    return torch.tensor(data[border1:border2]).float().t().unsqueeze(1)

def epoch(mode, data, net, optimizer, criterion, args):
    loss_avg = 0
    MSE_total, MAE_total = 0, 0
    num_b, num_sample = 0, 0
    net = net.to(args.device)
    data_loader, model_name = data['data_loader'], data['model']
    if('train' in mode):
        net.train()
    else:
        net.eval()

    for i_batch, (X, y) in enumerate(data_loader):
        X, y = X.to(args.device), y.to(args.device)
        y_pred = None

        if ('train' in mode) and ('ftd' in mode):
            def loss_fn(pred, target):
                return criterion(pred, target)
            
            optimizer.set_closure(loss_fn, X.permute(0, 2, 1, 3), y)
            y_pred, loss = optimizer.step()

        if model_name == 'DLinear' or model_name == 'PatchTST' or model_name == 'ModernTCN' or model_name == 'iTransformer' or model_name == 'xPatch':
            y_pred = net(X.permute(0, 2, 1, 3))
        elif model_name == 'MLP':
            y_pred = net(X.permute(0, 2, 1, 3))
            y_pred = y_pred[..., 0].permute(0, 2, 1)
        elif model_name == 'LSTM':
            y_pred = net(X.permute(0, 2, 1, 3))
            y_pred = y_pred[..., 0].permute(0, 2, 1)
        elif model_name == 'CNN':
            y_pred = net(X)
        else:
            raise NotImplementedError
        
        loss = criterion(y_pred, y)
        n_b = y.shape[0]
        loss_avg += loss.item() * n_b
        
        n_sample = torch.prod(torch.tensor(y.shape)).detach().cpu().numpy()
        MSE, MAE = calc_metric(y_pred, y, stage = 'train')
        MSE_total += MSE * n_sample
        MAE_total += MAE * n_sample
        
        num_b += n_b
        num_sample += n_sample

        if ('train' in mode) and ('ftd' not in mode):
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    MSE_total /= num_sample
    MAE_total /= num_sample
    loss_avg /= num_b
        
    return loss_avg, MSE_total, MAE_total

def evaluate_synset(it_eval, net, GCond, real_data_dict, args, input_len, output_len, use_data='val', return_loss=False):
    net = net.to(args.device)
    GCond.eval()

    if args.framework == 'HDT':
        syn_data = ifft(GCond.feat_syn.detach(), args, n=args.syn_len).to('cpu')
    else:
        syn_data = GCond.feat_syn.detach().to('cpu')


    lr = float(args.lr_teacher)
    Epoch = int(args.epoch_eval_train)
    optimizer = torch.optim.SGD(net.parameters(), lr=lr, momentum=args.net_mom)
    
    criterion = nn.MSELoss(reduction='mean').to(args.device)
    
    inter_step = 1
    syn_X, syn_Y = generate_dataset(syn_data, input_len, output_len, inter_step, syn=True)
    syn_X, syn_Y = syn_X.to(args.device), syn_Y.to(args.device)
    syn_dataset = TensorDataset(syn_X, syn_Y)
    syn_loader = DataLoader(syn_dataset,batch_size=args.batch_train,shuffle=True)
    
    test_loader = real_data_dict[use_data]
    
    time0 = time.time()
    MSE_list, MAE_list = [],[]
    
    for ep in range(Epoch+1):
        train_loss, train_MSE, train_MAE = epoch('train_evalsyn', data={'data_loader': syn_loader, 'model': args.model, 'GCond':GCond}, net=net, optimizer=optimizer, criterion=criterion, args=args)
        if(ep % 50 == 0 or ep == Epoch):
            log_verbose(args,"Evaluation SynSet id : {}, Time : {:.5f}\t Epoch: {}/{}\tTrain MSE: {:.4f}\tMAE: {:.4f}".format(it_eval, time.time()-time0, ep,Epoch, train_MSE, train_MAE))
        
        MSE_list.append(train_MSE)
        MAE_list.append(train_MAE)
        time0 = time.time()
            
        if(ep == Epoch):
            test_loss, test_MSE, test_MAE = epoch('test_evalsyn', data={'data_loader': test_loader, 'model': args.model,'GCond': GCond}, net = net, optimizer=None, criterion=criterion, args=args)
            res_str = "Evaluation SynSet id : {}, Epoch: {}\tTest MSE: {:.4f}\tMAE: {:.4f}".format(it_eval, ep, test_MSE, test_MAE)
            log_verbose(args, res_str)
        
    if return_loss:
        return net, MSE_list, MAE_list, test_MSE, test_MAE, train_loss, test_loss
    else:
        return net, MSE_list, MAE_list, test_MSE, test_MAE

def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')
    
def set_args(args):

    if 'ETT' in args.dataset:
        args.enc_in = 7
        args.dec_in = 7
        args.c_out = 7
    elif 'Electricity' in args.dataset:
        args.enc_in = 321
        args.dec_in = 321
        args.c_out = 321
        args.batch_train = 16
        args.batch_real = 16
        args.batch_syn = 16
    elif 'Exchange' in args.dataset:
        args.enc_in = 8
        args.dec_in = 8
        args.c_out = 8
    elif 'Traffic' in args.dataset:
        args.enc_in = 862
        args.dec_in = 862
        args.c_out = 862
        if args.syn_len == 192:
            args.batch_train = 16
            args.batch_real = 16
            args.batch_syn = 16
        else:
            args.batch_train = 8
            args.batch_real = 8
            args.batch_syn = 8
    elif 'Weather' in args.dataset:
        args.enc_in = 21
        args.dec_in = 21
        args.c_out = 21

    args.freq=None
    return args

def vis_syn_tensor(tensor, file_path, column=0, start=0, end=0, save=False):

    tensor = tensor.squeeze()
    tensor = tensor.t()
    if end == 0:
        end = tensor.shape[0]
    fig, ax = plt.subplots(figsize=(20, 5))
    #plt.figure(figsize=(20, 5))
    #plt.plot(tensor[start:end, column])
    ax.plot(tensor[start:end, column])
    ax.set_ylabel('Value')
    ax.set_title('Time Series Data Visualization')
    if save:
        fig.savefig(file_path)
        
    return fig

def ifft(t, args, n=None, dim=-1):
    return torch.fft.irfft(t, n=n, norm=args.fft_norm, dim=dim)

def fft(t, args, n=None, dim=-1):
    return torch.fft.rfft(t, n=n, norm=args.fft_norm, dim=dim)

# (channel, length)
def get_mask(freq, args, return_indices=False):

    if args.topk_indiv:
        #freq = freq.t()

        mask = torch.zeros_like(freq)
        _, indices = torch.topk(abs(freq), k=args.topk)
        if return_indices:
            return indices
        mask.scatter_(1, indices, 1.0)
        #mask[:, 0] = 0.0

        #mask = mask.t()
    else: 
        _, indices = torch.topk(abs(freq).mean(0), k=args.topk)
        mask = torch.zeros_like(freq)
        mask[:, indices] = 1.0 

    mask = mask.to(args.device)
    
    return mask

def adjust_learning_rate(optimizer, scheduler, epoch, args, printout=False):
    # lr = args.learning_rate * (0.2 ** (epoch // 2))

    lr_adjust = {epoch: args.lr_teacher if epoch < 3 else args.lr_teacher * (0.9 ** ((epoch - 3) // 1))}
    if epoch in lr_adjust.keys():
        lr = lr_adjust[epoch]
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr
        if printout: print('Updating learning rate to {}'.format(lr))