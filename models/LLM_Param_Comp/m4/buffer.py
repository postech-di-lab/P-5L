import os
import argparse
import torch
import torch.nn as nn
from utils import *
from torch.utils.data import TensorDataset, DataLoader
from model import STmodels
import numpy as np
import warnings
import time

warnings.filterwarnings("ignore", category=DeprecationWarning)
set_seed(7)

def main(args):
    if args.FTD == 0:
        args.save_dir = f'./buffers/{args.dataset}/{args.model}/'
    else:
        args.save_dir = f'./buffers/{args.dataset}/{args.model}_FTD/'
        
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    log_verbose(args, "Args : {}\n----------------".format(args.__dict__))
    
    
    input_len = args.seq_len
    output_len = args.pred_len
    
    #TS [C 1 L]

    series = {flag: get_TS(args, flag) for flag in ['train', 'val', 'test']}
    args.N = series['train'].shape[0]

    data_devided = {}
    for k,v in series.items():
        data_devided[k] = {}
        data_devided[k]['X'], data_devided[k]['Y'] = generate_dataset(v, input_len, output_len, args.inter_step_real)

    
    data_sets, data_loaders = {}, {}
    for k,v in data_devided.items():
        data_sets[k] = TensorDataset(v['X'].detach(),v['Y'].detach())
        print('{} : X is {}, Y is {}'.format(k, v['X'].shape, v['Y'].shape))
        if(k=='val'):
            continue
        data_loaders[k] = DataLoader(data_sets[k], batch_size=args.batch_train, shuffle=True)


    save_dir = os.path.join(args.buffer_path, args.dataset)
    if args.FTD == 0:
        mode_prefix = ''
        save_dir = os.path.join(save_dir, args.model)
    else:
        mode_prefix = 'ftd_'
        save_dir = os.path.join(save_dir, args.model + '_FTD')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    criterion = nn.MSELoss(reduction='mean').to(args.device)
    trajectories = []
    
    for it in range(0, args.num_experts):
        print("======================")
        print("Trajectory ID : {}".format(it))
        
        teacher_net = STmodels.get_network(args).to(args.device)
        teacher_net.train()
        lr = 0.0001
        
        if args.FTD == 0:
            teacher_optim = torch.optim.SGD(teacher_net.parameters(), lr=lr, momentum=args.mom, weight_decay=args.l2)
        else:
            from gsam import GSAM, ProportionScheduler
            base_optimizer = torch.optim.SGD(teacher_net.parameters(), lr=lr, momentum=args.mom, weight_decay=args.l2)
            scheduler = torch.optim.lr_scheduler.StepLR(base_optimizer, step_size=args.train_epochs, gamma=1)
            rho_scheduler = ProportionScheduler(pytorch_lr_scheduler=scheduler, max_lr=lr, min_lr=lr,
                max_value=2.0, min_value=2.0)
            teacher_optim = GSAM(params=teacher_net.parameters(), base_optimizer=base_optimizer, 
                    model=teacher_net, gsam_alpha=0.4, rho_scheduler=rho_scheduler, adaptive=True)
        
        teacher_optim.zero_grad()
        timestamps = []
        timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])
        
        time0 = time.time()
        for e in range(args.train_epochs):
            _, train_MSE, train_MAE = epoch(mode_prefix+'train', data={'data_loader': data_loaders['train'], 'model': args.model}, net=teacher_net, optimizer=teacher_optim, criterion=criterion, args=args)
            _, test_MSE, test_MAE = epoch(mode_prefix+'test', data={'data_loader': data_loaders['test'], 'model': args.model}, net=teacher_net, optimizer=teacher_optim, criterion=criterion, args=args)
            
            log_verbose(args, "Epoch: {}\tTrain MSE: {:.4f}\tMAE: {:.4f}".format(e, train_MSE, train_MAE))
            log_verbose(args, "Epoch: {}\tTest MSE: {:.4f}\tMAE: {:.4f}".format(e, test_MSE, test_MAE))
            print("Cost : {:.3f}s".format(time.time() - time0))
            time0 = time.time()

            timestamps.append([p.detach().cpu() for p in teacher_net.parameters()])
            
        trajectories.append(timestamps)
        
        if len(trajectories) == args.save_interval:
            n = 0
            while(os.path.exists(os.path.join(save_dir, "replay_buffer_{}.pt".format(n)))):
                n += 1
            print("Saving {}".format(os.path.join(save_dir, "replay_buffer_{}.pt".format(n))))
            torch.save(trajectories, os.path.join(save_dir, "replay_buffer_{}.pt".format(n)))
            trajectories = []
            
            
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')
    parser.add_argument('--dataset', type=str, default='ETTh1', help='dataset')
    parser.add_argument('--model', type=str, default='DLinear', help='model')
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='buffer path')
    parser.add_argument('--batch_train', type=int, default=64, help='batch size for training networks')
    parser.add_argument('--num_experts', type=int, default=50, help='training iterations')
    parser.add_argument('--lr_teacher', type=float, default=1e-4, help='learning rate for updating network parameters')
    parser.add_argument('--mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--l2', type=float, default=0, help='l2 regularization')
    parser.add_argument('--train_epochs', type=int, default=80)
    parser.add_argument('--save_interval', type=int, default=5)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--FTD', type=int, default=0)
    parser.add_argument('--seq_len', type=int, default=96)
    parser.add_argument('--pred_len', type=int, default=96)
    parser.add_argument('--inter_step_real', type=int, default=1, help='Inter step')


    parser.add_argument('--embed_type', type=int, default=0, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size') # DLinear with --individual, use this hyperparameter as the number of channels
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=128, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=16, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=3, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=256, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--dropout', type=float, default=0.0, help='dropout')
    parser.add_argument('--fc_dropout', type=float, default=0.0, help='fully connected layer dropout')
    parser.add_argument('--head_dropout', type=float, default=0.0, help='head dropout')
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    parser.add_argument('--stride', type=int, default=8, help='stride')
    parser.add_argument('--padding_patch', default='end', help='None: None; end: padding on the end')
    parser.add_argument('--revin', type=int, default=0, help='RevIN; True 1 False 0')
    parser.add_argument('--affine', type=int, default=0, help='RevIN-affine; True 1 False 0')
    parser.add_argument('--subtract_last', type=int, default=0, help='0: subtract mean; 1: subtract last')
    parser.add_argument('--decomposition', type=int, default=0, help='decomposition; True 1 False 0')
    parser.add_argument('--kernel_size', type=int, default=25, help='decomposition-kernel')
    parser.add_argument('--individual', type=int, default=0, help='individual head; True 1 False 0')
    
    parser.add_argument('--stem_ratio', type=int, default=6, help='stem ratio')
    parser.add_argument('--downsample_ratio', type=int, default=2, help='downsample_ratio')
    parser.add_argument('--ffn_ratio', type=int, default=8, help='ffn_ratio')
    parser.add_argument('--patch_size', type=int, default=8, help='the patch size')
    parser.add_argument('--patch_stride', type=int, default=4, help='the patch stride')

    parser.add_argument('--num_blocks', nargs='+',type=int, default=[1], help='num_blocks in each stage')
    parser.add_argument('--large_size', nargs='+',type=int, default=[51], help='big kernel size')
    parser.add_argument('--small_size', nargs='+',type=int, default=[5], help='small kernel size for structral reparam')
    parser.add_argument('--dims', nargs='+',type=int, default=[64, 64, 64, 64], help='dmodels in each stage')
    parser.add_argument('--dw_dims', nargs='+',type=int, default=[64, 64, 64, 64])

    parser.add_argument('--small_kernel_merged', type=str2bool, default=False, help='small_kernel has already merged or not')
    parser.add_argument('--call_structural_reparam', type=bool, default=False, help='structural_reparam after training')
    parser.add_argument('--use_multi_scale', type=str2bool, default=False, help='use_multi_scale fusion')


    # iTransformer
    parser.add_argument('--exp_name', type=str, required=False, default='MTSF', help='experiemnt name, options:[MTSF, partial_train]')
    parser.add_argument('--channel_independence', type=bool, default=False, help='whether to use channel_independence mechanism')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--class_strategy', type=str, default='projection', help='projection/average/cls_token')
    parser.add_argument('--target_root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--target_data_path', type=str, default='electricity.csv', help='data file')
    parser.add_argument('--efficient_training', type=bool, default=False, help='whether to use efficient_training (exp_name should be partial train)') # See Figure 8 of our paper for the detail
    parser.add_argument('--use_norm', type=int, default=True, help='use norm and denorm')
    parser.add_argument('--partial_start_index', type=int, default=0, help='the start index of variates for partial training, '
                                                                           'you can select [partial_start_index, min(enc_in + partial_start_index, N)]')
    parser.add_argument('--output_attention', action='store_true', help='whether to output attention in ecoder')
    parser.add_argument('--embed', type=str, default='timeF',
               help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')

    # xPatch
    parser.add_argument('--ma_type', type=str, default='ema', help='reg, ema, dema')
    parser.add_argument('--alpha_xpatch', type=float, default=0.3, help='alpha')
    parser.add_argument('--beta_xpatch', type=float, default=0.3, help='beta')


    args = parser.parse_args()

    args = set_args(args)
    main(args)

