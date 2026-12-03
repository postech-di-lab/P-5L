import torch
import numpy as np
from utils import *
from pdb import set_trace as st



def MTT(args, GCond, syn_X_total, syn_Y_total, student_net, student_params, target_params, param_dist, criterion, data_loaders):
    G = None

    for step in range(args.syn_steps):
        b = args.batch_syn
        perm = torch.randperm(syn_X_total.shape[0])[:b]
        syn_X = syn_X_total[perm,:,:]
        syn_Y = syn_Y_total[perm,:,:]
        
        syn_X = syn_X.permute(0, 2, 1, 3)
        target_Y = student_net(syn_X, flat_param=target_params)
        y_pred = student_net(syn_X, flat_param=student_params)
            
        syn_Y = syn_Y * args.alpha + target_Y * (1 - args.alpha)
        mse_loss = criterion(y_pred, syn_Y)
        grad = torch.autograd.grad(mse_loss, student_params, create_graph=True, allow_unused=True)[0]
        
        if args.framework == 'TESLA':
            if G == None:
                G = grad
            else:
                G = G + grad
        
        student_params = student_params - args.lr_init * grad
    
    if args.framework != 'TESLA':
        if args.framework == 'PP':
            epsilon = 0.02
            with torch.no_grad():
                for i in range(len(student_params)):
                    if torch.abs(student_params[i] / target_params[i] - 1) < epsilon:
                        student_params[i] = target_params[i]
            
        param_loss = torch.nn.functional.mse_loss(student_params, target_params, reduction="sum")
        param_loss /= param_dist
        param_loss_return = param_loss.item()
        loss = param_loss / param_loss.item()
    else:
        l1 = 2 * args.lr_init * (target_params - student_params).T @ grad
        l2 = 2 * (args.lr_init ** 2) * G.T @ grad
        loss = l1 + l2
        param_loss_return = loss.item()


    GCond.optimizer_feat.zero_grad()
    loss.backward()
    GCond.optimizer_feat.step()

    return param_loss_return, 0

def HDT(args, GCond, student_net, student_params, target_params, param_dist, criterion, series_train):

    ts = series_train.squeeze(1)
    n, l = ts.shape
    x_idx = np.random.randint(l - args.syn_len)
    x_sub = ts[:, x_idx:x_idx + args.syn_len]
    f_x = fft(x_sub, args).to(args.device)
    mask = get_mask(f_x, args)
    f_x = f_x * mask
    f_x = f_x.unsqueeze(1)
    f_s = GCond.feat_syn * mask.unsqueeze(1)

    freq_loss = torch.nn.functional.l1_loss(abs(f_x), abs(f_s), reduction='mean')

    syn_data = ifft(f_s, args, n=args.syn_len)
    syn_X_total, syn_Y_total = generate_dataset(syn_data, args.seq_len, args.pred_len, args.inter_step_syn, syn=True)
    syn_X_total, syn_Y_total = syn_X_total.to(args.device), syn_Y_total.to(args.device)

    for step in range(args.syn_steps):
        b = args.batch_syn
        perm = torch.randperm(syn_X_total.shape[0])[:b]
        syn_X = syn_X_total[perm,:,:]
        syn_Y = syn_Y_total[perm,:,:]
        
        syn_X = syn_X.permute(0, 2, 1, 3)
        target_Y = student_net(syn_X, flat_param=target_params)
        y_pred = student_net(syn_X, flat_param=student_params)
            
        syn_Y = syn_Y * args.alpha + target_Y * (1 - args.alpha)
        mse_loss = criterion(y_pred, syn_Y)
        grad = torch.autograd.grad(mse_loss, student_params, create_graph=True, allow_unused=True)[0]
        
        student_params = student_params - args.lr_init * grad
    
    param_loss = torch.nn.functional.mse_loss(student_params, target_params, reduction="sum")
    param_loss /= param_dist

    loss = param_loss + freq_loss * args.lambda_freq

    GCond.optimizer_feat.zero_grad()
    loss.backward()
    GCond.optimizer_feat.step()
    
    return param_loss.item(), freq_loss.item()

def DC(args, GCond, syn_X_total, syn_Y_total, student_net, student_params, data_loaders, criterion):
    for step in range(args.syn_steps):
        b = args.batch_syn
        perm = torch.randperm(syn_X_total.shape[0])[:b]
        syn_X = syn_X_total[perm,:,:]
        index = np.random.randint(len(data_loaders['train']))
        for i, (X, Y) in enumerate(data_loaders['train']):
            if i == index:
                real_X, real_Y = X.to(args.device), Y.to(args.device)
                break  
        
        syn_X = syn_X.permute(0, 2, 1, 3)
        y_pred = student_net(syn_X, flat_param = student_params)
        y_pred_real = student_net(real_X.permute(0, 2, 1, 3), flat_param=student_params)
            
        mse_loss_1 = criterion(y_pred, syn_Y_total[perm,:,:])
        mse_loss_2 = criterion(y_pred_real, real_Y)
        
        grad_1 = torch.autograd.grad(mse_loss_1, student_params, create_graph=True, allow_unused=True)[0]
        grad_2 = torch.autograd.grad(mse_loss_2, student_params, create_graph=True, allow_unused=True)[0]
        
        grad_loss = torch.nn.functional.mse_loss(grad_1, grad_2, reduction="mean")
        GCond.optimizer_feat.zero_grad()
        grad_loss.backward(retain_graph=True)
        GCond.optimizer_feat.step()
        
        student_params = student_params - args.lr_init * grad_1
    
    return grad_loss.item(), 0
        

    