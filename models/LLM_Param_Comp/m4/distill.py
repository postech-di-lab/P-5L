import os
import argparse
import torch
import torch.nn as nn
from utils import *
from torch.utils.data import TensorDataset, DataLoader
from model import STmodels, gcond
import copy
import numpy as np
import warnings
from torchreparam import ReparamModule
import warnings
import datetime
from framework import *

warnings.filterwarnings("ignore", category=DeprecationWarning)

orig_args = None

def main(args):
    curr_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    args.curr_time = curr_time
    framework = args.framework

    if args.framework == 'HDT':
        args.base = True

    if args.base:
        args.cond_gap = args.Iteration + 10

    if args.cond_gap > args.Iteration:
        #save_dir = os.path.join(".", "logged_files_baseline", framework, args.dataset, args.curr_time)
        save_dir = os.path.join(".", 'logged_files', f'{args.dataset}_{args.syn_len}_{args.model}_{framework}{args.label}_{args.curr_time}')
    else:
        #save_dir = os.path.join(".", "logged_files", framework, args.dataset, args.curr_time)
        save_dir = os.path.join(".", 'logged_files', f'{args.dataset}_{args.syn_len}_{args.model}_{framework}Cond{args.label}_{args.curr_time}')


    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    args.save_dir = save_dir
    args.curr_time = curr_time
    
    args.device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    log_verbose(args,"Args : {}\n----------------".format(args.__dict__))


    input_len = args.seq_len
    output_len = args.pred_len

    series = {flag: get_TS(args, flag) for flag in ['train', 'val', 'test']}
    N, L = series['train'].shape[0], series['train'].shape[2]
    args.N, args.L = N, L
    

    data_devided = {}
    for k,v in series.items():
        data_devided[k] = {}
        data_devided[k]['X'], data_devided[k]['Y'] = generate_dataset(v, input_len, output_len, args.inter_step_real)
    
    data_sets, data_loaders = {}, {}
    for k,v in data_devided.items():
        data_sets[k] = TensorDataset(v['X'].detach(),v['Y'].detach())
        print('{} : X is {}, Y is {}'.format(k, v['X'].shape, v['Y'].shape))
        data_loaders[k] = DataLoader(data_sets[k], batch_size=args.batch_train, shuffle=True)

    
    eval_it_pool = np.arange(0, args.Iteration + 1, args.eval_it).tolist()
    
    model_eval_pool = [args.model]
    
    log_verbose(args,"Eval_it_pool : {}\tmodel_eval_pool : {}".format(eval_it_pool, model_eval_pool))

    
    GCond = gcond.GCOND(series['train'], args, device=args.device)
    criterion = nn.MSELoss().to(args.device)
    
    expert_dir = os.path.join(args.buffer_path, args.dataset)
    if args.framework == 'FTD':
        expert_dir = os.path.join(expert_dir, args.model + '_FTD')
    else:
        expert_dir = os.path.join(expert_dir, args.model)
    log_verbose(args,"Expert Dir : {}".format(expert_dir))
    
    if args.framework == 'IDM':
        Q_model_pool = []
        Q_max_len = 8
    
    if args.load_all:
        buffer = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            buffer = buffer + torch.load(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))

    else:
        expert_files = []
        n = 0
        while os.path.exists(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n))):
            expert_files.append(os.path.join(expert_dir, "replay_buffer_{}.pt".format(n)))
            n += 1
        if n == 0:
            raise AssertionError("No buffers detected at {}".format(expert_dir))
        file_idx = 0
        expert_idx = 0
        random.shuffle(expert_files)
        
        start_trajec = 0
        if args.framework == 'DATM':
            end_trajec = 2
        else:
            end_trajec = args.max_start_epoch
        
        log_verbose(args,"loading file {}".format(expert_files[file_idx]))
        buffer = torch.load(expert_files[file_idx])
        random.shuffle(buffer)
    
    best_MSE = {m: 99999999.0 for m in model_eval_pool}
    best_MSE_std = {m: 99999999.0 for m in model_eval_pool}
    
    for it in range(0, args.Iteration + 1):
        save_this_it = False
        
        condition = it in eval_it_pool

        if condition:
            for model_eval in model_eval_pool:
                log_verbose(args,'-------------------------\nEvaluation\nmodel_train = %s, model_eval = %s, iteration = %d'%(args.model, model_eval, it))
                
                MSE_train, MAE_train, = [], []
                MSE_test, MAE_test, = [], []
                
                for it_eval in range(args.num_eval):
                    net_eval = STmodels.get_network(args).to(args.device)

                    eval_GCond = copy.deepcopy(GCond)
                    __, MSE_list, MAE_list, test_MSE, test_MAE = evaluate_synset(it_eval=it_eval, net=net_eval, GCond=eval_GCond, input_len=input_len,
                                                                                output_len=output_len, real_data_dict = data_loaders, args=args, use_data='val')
                    
                    MSE_train.append(MSE_list)
                    MAE_train.append(MAE_list)
                    MSE_test.append(test_MSE)
                    MAE_test.append(test_MAE)



                MSE_train = np.array(MSE_train)
                MAE_train = np.array(MAE_train)
                MSE_test = np.array(MSE_test)
                MAE_test = np.array(MAE_test)
                
                log_verbose(args,"Eval MSE: {:.5f} +/- {:.5f}".format(MSE_test.mean(), MSE_test.std()))
                log_verbose(args,"Eval MAE: {:.5f} +/- {:.5f}".format(MAE_test.mean(), MAE_test.std()))


                if MSE_test.mean() < best_MSE[model_eval]:
                    best_MSE[model_eval] = MSE_test.mean()
                    best_MSE_std[model_eval] = MSE_test.std()
                    save_this_it = True

                    log_verbose(args,"This is the best model so far!")    
                    
        if save_this_it or it in eval_it_pool:
            with torch.no_grad():
                GCond.save_syn(save_dir, it)
                if save_this_it:
                    GCond.save_syn(save_dir, 'best')
                    log_verbose(args,"Synthetic Training Epoch : {}, Saved Best!".format(it))
            save_this_it = False
        
        student_net = STmodels.get_network(args).to(args.device)
        student_net = ReparamModule(student_net)
        student_net.train()

        if args.load_all:
            expert_trajectory = buffer[np.random.randint(0, len(buffer))]
        else:
            expert_idx += 1
            if expert_idx == len(buffer):
                expert_idx = 0
                file_idx += 1
                if file_idx == len(expert_files):
                    file_idx = 0
                    random.shuffle(expert_files)
                
                log_verbose(args,"loading file {}".format(expert_files[file_idx]))
                del buffer
                buffer = torch.load(expert_files[file_idx])
                random.shuffle(buffer)
            expert_trajectory = buffer[expert_idx]
        
        if args.framework == 'DATM':
            if it % 40 == 0 and it != 0:
                start_trajec = min(start_trajec+1, args.max_start_epoch+8)
                end_trajec = min(end_trajec+1, args.max_start_epoch+12)

        condition = ((it + 1) % args.cond_gap) != 0
        if condition:
            GCond.feat_syn.requires_grad = True
        else:
            GCond.feat_syn.requires_grad = False
            
        start_epoch = np.random.randint(start_trajec, end_trajec)
        
        for multi_step in range(args.multistep):
            if args.framework == 'HDT':
                syn_data = ifft(GCond.feat_syn, args, n=args.syn_len)
            else:
                syn_data = GCond.feat_syn
                syn_X_total, syn_Y_total = generate_dataset(syn_data, input_len, output_len, args.inter_step_syn, syn=True)
                syn_X_total, syn_Y_total = syn_X_total.to(args.device), syn_Y_total.clone().to(args.device).detach()
 
                        
            target_params = expert_trajectory[start_epoch + args.expert_epochs].copy()
            target_params = torch.cat([p.data.reshape(-1).to(args.device) for p in target_params], 0)
            starting_params = expert_trajectory[start_epoch].copy()

            # Framework Module
            if condition:
                starting_params = expert_trajectory[start_epoch].copy()
                student_params = torch.cat([p.data.reshape(-1).to(args.device) for p in starting_params], 0).requires_grad_(True)
                starting_params = torch.cat([p.data.reshape(-1).to(args.device) for p in starting_params], 0)
                param_dist = torch.nn.functional.mse_loss(starting_params, target_params, reduction="sum")

                # param loss, freq loss
                if args.framework in ['MTT', 'TESLA']:
                    param_loss, freq_loss = MTT(args, GCond, syn_X_total, syn_Y_total, student_net, student_params, target_params, param_dist, criterion, data_loaders)
                elif args.framework == 'HDT':
                    param_loss, freq_loss = HDT(args, GCond, student_net, student_params, target_params, param_dist, criterion, series['train'])
                elif args.framework == 'DC':
                    param_loss, freq_loss = DC(args, GCond, syn_X_total, syn_Y_total, student_net, student_params, data_loaders, criterion)
                else:
                    raise(NotImplementedError)
                log_verbose(args,"Synthetic Training Epoch : {}, step : {}, Param loss : {:.4f}, Aux loss : {:.4f}"
            .format(it, multi_step, param_loss, freq_loss))
            
            #CondTSF
            if not condition:
                model_index = np.random.randint(n)
                expert_dir = f'./buffers/{args.dataset}/DLinear/replay_buffer_{model_index}.pt'
                #del buffer
                buffer2 = torch.load(expert_dir)
                expert_trajectory2 = buffer2[0]
                target_params = expert_trajectory2[-1].copy()
                target_params = torch.cat([p.data.reshape(-1).to(args.device) for p in target_params], 0)
                
                expert_net = STmodels.get_network(args, model='DLinear').to(args.device)
                expert_net = ReparamModule(expert_net)
                expert_net.eval()
                
                with torch.no_grad():
                    target_Y = expert_net(syn_X_total.permute(0, 2, 1, 3), flat_param=target_params)
            
                begin = input_len
                cnt = 0
                while cnt < target_Y.shape[0]:
                    GCond.feat_syn[:, 0, begin:begin+output_len] = (1 - args.beta) * GCond.feat_syn[:, 0, begin:begin+output_len] + args.beta * target_Y[cnt]
                    cnt += 1
                    begin += args.inter_step_syn

                del buffer2



    GCond.load_best_syn(save_dir)
    
    model_eval_pool = ['DLinear', 'iTransformer', 'xPatch']
    MSE_final, MAE_final = {m:[] for m in model_eval_pool}, {m:[] for m in model_eval_pool}

    MSE_avg = []
    #torch.cuda.empty_cache()
    orig_model = args.model
    for model_eval in model_eval_pool:

        args.model = model_eval
        args = set_args(args)
        print(args)

        log_verbose(args,'-------------------------\nFinal Evaluation\nmodel_train = %s, model_eval = %s'%(args.model, model_eval))
        for it_eval in range(args.num_eval):
            args.model = model_eval
            net_eval = STmodels.get_network(args).to(args.device)
            eval_GCond = copy.deepcopy(GCond)
            __, MSE_list, MAE_list, test_MSE, test_MAE = evaluate_synset(it_eval=it_eval, net=net_eval, GCond=eval_GCond, input_len=input_len,
                                                                        output_len=output_len, real_data_dict = data_loaders, args=args, use_data='test')
            
            MSE_final[model_eval].append(test_MSE)
            MAE_final[model_eval].append(test_MAE)
            #del net_eval
            #torch.cuda.empty_cache()

        MSE_final[model_eval] = np.array(MSE_final[model_eval])
        MAE_final[model_eval] = np.array(MAE_final[model_eval])
        
        log_verbose(args, f"Final Eval MSE on {model_eval}: {MSE_final[model_eval].mean():.3f} +/- {MSE_final[model_eval].std():.3f}")
        log_verbose(args, f"Final Eval MAE on {model_eval}: {MAE_final[model_eval].mean():.3f} +/- {MAE_final[model_eval].std():.3f}")

        with open(f'{save_dir}/results.txt', 'a') as f:
            f.write(f'{framework}_{args.dataset}: {model_eval} MSE: {MSE_final[model_eval].mean():.3f} +/- {MSE_final[model_eval].std():.3f}\n')

        MSE_avg.append(MSE_final[model_eval].mean())

    log_verbose(args, f"Final Eval MSE Avg: {np.mean(MSE_avg):.3f} +/- {np.std(MSE_avg):.3f}")
    args.model = orig_model





if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Parameter Processing')

    # General Parameters
    parser.add_argument('--dataset', type=str, default='ETTh1', help='dataset')
    parser.add_argument('--model', type=str, default='DLinear', help='model')
    parser.add_argument('--Iteration', type=int, default=1000, help='how many distillation steps to perform')
    parser.add_argument('--eval_it', type=int, default=50, help='how often to evaluate')
    parser.add_argument('--lr_teacher', type=float, default=1e-4, help='initialization for synthetic learning rate')
    parser.add_argument('--lr_init', type=float, default=3e-4, help='initialization for synthetic learning rate')
    parser.add_argument('--lr_feat', type=float, default=0.01, help='learning rate for updating synthetic sequences')
    parser.add_argument('--data_path', type=str, default='data', help='dataset path')
    parser.add_argument('--buffer_path', type=str, default='./buffers', help='buffer path')
    parser.add_argument('--load_all', action='store_true', help="only use if you can fit all expert trajectories into RAM")
    parser.add_argument('--num_eval', type=int, default=2, help='how many networks to evaluate on')
    parser.add_argument('--epoch_eval_train', type=int, default=250, help='epochs to train a model with synthetic data')
    parser.add_argument('--max_start_epoch', type=int, default=4, help='max epoch we can start at')
    parser.add_argument('--expert_epochs', type=int, default=2, help='how many expert epochs the target params are')
    parser.add_argument('--syn_steps', type=int, default=20, help='how many steps to take on synthetic data')
    parser.add_argument('--batch_real', type=int, default=64, help='batch size for real data')
    parser.add_argument('--batch_syn', type=int, default=64, help='batch size for synthetic data')
    parser.add_argument('--batch_train', type=int, default=64, help='batch size for training networks')
    parser.add_argument('--net_mom', type=float, default=0.9, help='momentum')
    parser.add_argument('--framework',type = str, default='MTT', help='name of framework')
    parser.add_argument('--multistep', type=int, default=2, help='times of updating on one trajectory')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device index')
    parser.add_argument('--alpha', type=float, default=0.2, help='soft label ratio')
    parser.add_argument('--cond_gap', type=int, default=3, help='Epoch gap of using CondTSF')
    parser.add_argument('--beta', type=float, default=0.01, help='CondTSF addtive ratio')
    #parser.add_argument('--condensing_ratio', type=str, default='oneshot', help='Condensing ratio, can be choosed from (oneshot, standard, 3-standard)')
    parser.add_argument('--seq_len', type=int, default=96, help='sequence length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction length')
    parser.add_argument('--inter_step_real', type=int, default=1, help='Inter step')
    parser.add_argument('--inter_step_syn', type=int, default=1, help='Inter step')
    parser.add_argument('--syn_len', type=int, default=192, help='syn len')

    # network parameters
    parser.add_argument('--embed_type', type=int, default=0, help='0: default 1: value embedding + temporal embedding + positional embedding 2: value embedding + temporal embedding 3: value embedding + positional embedding 4: value embedding')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size') 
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
    parser.add_argument('--revin', type=int, default=1, help='RevIN; True 1 False 0')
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

    # HDT
    parser.add_argument('--wandb', action='store_true', default=False, help='use wandb')
    parser.add_argument('--label', type=str, default='', help='label for wandb')
    parser.add_argument('--base', action='store_true', default=False, help='without Cond')
    parser.add_argument('--init_type', type=str, default='real', help='initialization type')
    parser.add_argument('--fft_norm', type=str, default='forward', help='fft normalization')
    parser.add_argument('--topk_indiv', type=bool, default=False, help='topk individual')
    parser.add_argument('--topk', type=int, default=0, help='topk')
    parser.add_argument('--lambda_freq', type=float, default=0.01, help='lambda fo frequency loss')


    # iTransformer
    parser.add_argument('--exp_name', type=str, required=False, default='MTSF', help='experiemnt name, options:[MTSF, partial_train]')
    parser.add_argument('--channel_independence', type=bool, default=False, help='whether to use channel_independence mechanism')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)
    parser.add_argument('--class_strategy', type=str, default='projection', help='projection/average/cls_token')
    parser.add_argument('--target_root_path', type=str, default='./data/electricity/', help='root path of the data file')
    parser.add_argument('--target_data_path', type=str, default='electricity.csv', help='data file')
    parser.add_argument('--efficient_training', type=bool, default=False, help='whether to use efficient_training (exp_name should be partial train)')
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


    parser.add_argument('--wandb_project', type=str, default='HDT', help='wandb project name')

    args = parser.parse_args()

    args = set_args(args)

    if args.topk == 0:
        args.topk = args.syn_len // 4


    main(args)
        

