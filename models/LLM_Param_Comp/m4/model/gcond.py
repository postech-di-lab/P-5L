import torch
import torch.nn as nn
import os
from utils import *

class GCOND(nn.Module):
    def __init__(self, true_series, args, device='cuda'):
        super(GCOND, self).__init__()
        self.args = args
        self.device = device
        

        self.Dist_N, self.Dist_L = args.N, args.syn_len
        
        self.true_series = true_series
        self.feat_syn = nn.Parameter(torch.FloatTensor(self.Dist_N, 1, self.Dist_L).to(device))
        self.reset_parameters()
        if args.framework == 'HDT':
            freq = fft(self.feat_syn.detach().clone(), args)
            self.feat_syn = nn.Parameter(freq)
        self.optimizer_feat = torch.optim.Adam([self.feat_syn], lr=args.lr_feat)
        self.optimizer_feat.zero_grad()
        
        log_verbose(args,'feat_syn: ({})'.format(self.feat_syn.shape))
        
    def reset_parameters(self):
        if self.args.init_type == 'real':
        # use true data to initialize the synthetic data
            true_series = torch.tensor(self.true_series, dtype=torch.float).to(self.args.device)
            N_true, _, L_true = true_series.shape
            
            # Original random select
            select_start = torch.randint(0, L_true - self.Dist_L, (1,))
            
            # Fixed start selection
            # select_start = int((L_true - self.Dist_L) / 2)
            select_series = true_series[:,:,select_start:select_start + self.Dist_L]
        elif self.args.init_type == 'random':
            select_series = torch.rand(self.Dist_N, 1, self.Dist_L).to(self.args.device) * 0.01
            self.feat_syn.data.uniform_(-0.01, 0.01)

        self.feat_syn.data.copy_(select_series)
            

    def save_syn(self, save_dir, name):
        torch.save(self.feat_syn.detach().cpu().numpy(), os.path.join(save_dir,'feat_{}'.format(name)))

        
    def load_best_syn(self, save_dir):
        syn_feat = torch.from_numpy(torch.load(os.path.join(save_dir,'feat_best'), weights_only=False))
        self.feat_syn = nn.Parameter(syn_feat.to(self.args.device))

