import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

class TopkSoftmax(nn.Module):
    def __init__(self, args):
            
            super().__init__()
            self.args = args
            self.num_lenses = args.num_lenses
            self.dim = args.hidden_size

    def gumbel_softmax_topk(self,logits, k):

        gumbels = -torch.empty_like(logits).exponential_().log()
        gumbels = (logits + gumbels)
        y_soft = gumbels.softmax(dim=-1)
        
        _, indices_hard = torch.topk(gumbels, k, dim=-1)
        y_hard = torch.zeros_like(logits).scatter_(-1, indices_hard, 1.0)
        y_hard = y_hard - y_soft.detach() + y_soft

        return y_soft, y_hard, indices_hard
    
    def forward(self, input_logits, type='train'):

        combined_logits = input_logits

        gumbel_soft_probs, gumbel_hard_probs, selected_lenses \
            = self.gumbel_softmax_topk(combined_logits, self.args.training_k)
        
        return combined_logits, gumbel_soft_probs, gumbel_hard_probs, selected_lenses
        


class NoisyGating(nn.Module):
    def __init__(self, args):
        super(NoisyGating, self).__init__()
        self.args = args
        self.w_gate = nn.Parameter(torch.zeros(args.hidden_size, args.num_lenses), requires_grad=True)
        self.w_noise = nn.Parameter(torch.zeros(args.hidden_size, args.num_lenses), requires_grad=True)

        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.noise_epsilon = 1e-2

    def forward(self, x, type='train'):
        clean_logits = x @ self.w_gate
        if type == 'train':
            raw_noise_stddev = x @ self.w_noise
            noise_stddev = ((F.softplus(raw_noise_stddev) + self.noise_epsilon))
            noisy_logits = clean_logits + (torch.randn_like(clean_logits) * noise_stddev)
            logits = noisy_logits
        else:
            logits = clean_logits

        return logits
    
class FFN(nn.Module):

    def __init__(self,args):
        super(FFN, self).__init__()
        self.dense_1 = nn.Linear(args.hidden_size, args.inner_size)
        self.intermediate_act_fn = self.get_hidden_act(args.act_fn)

        self.dense_2 = nn.Linear(args.inner_size, args.hidden_size)
        self.layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
    
    def get_hidden_act(self, act):
        ACT2FN = {
            "gelu": F.gelu,
            "relu": F.relu,
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
        }
        return ACT2FN[act]

    def forward(self, input_tensor):
        hidden_states = self.dense_1(input_tensor)
        hidden_states = self.intermediate_act_fn(hidden_states)

        hidden_states = self.dense_2(hidden_states)
        hidden_states = self.dropout(hidden_states)
        hidden_states = self.layer_norm(hidden_states + input_tensor)

        return hidden_states

class SemanticAnchorRouter(nn.Module):

    def __init__(self, args):
        super(SemanticAnchorRouter, self).__init__()
        self.args = args
        self.topk_softmax = TopkSoftmax(args)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.epsilon = 1e-24
        self.decision_network = NoisyGating(args)
    
    def create_num_mask(self, sequence: torch.Tensor, num: int) -> torch.Tensor:
        
        mask = (sequence == num).int() # [batch_size, seq_len]
        # mask = [[1, 1, 0, 1]]
        mask_matrix = mask.unsqueeze(1).expand(mask.shape[0], mask.shape[1], mask.shape[1])
        # [
        #     [1, 1, 0, 1],
        #     [1, 1, 0, 1],
        #     [1, 1, 0, 1],
        #     [1, 1, 0, 1]
        # ]
        return mask_matrix

    def check_psa(self, logits, stochastic_perspective_mask):
        """
        Check if any lens is inactive in the batch.
        Top 1 lens is always active.
        """
        top_idx = logits.argmax(dim=-1)
        top_onehot = F.one_hot(top_idx, num_classes=self.args.num_lenses).float()
        stochastic_perspective_mask = torch.max(stochastic_perspective_mask, top_onehot)

        return stochastic_perspective_mask
    
    def forward(self, x, epoch, type='train'):

        logits = self.decision_network(x, type=type)  # shape: [batch_size, seq_length, num_lenses]

        perspective_dropout_rate = self.args.perspective_dropout
        stochastic_perspective_mask = (torch.rand((x.size(0), x.size(1), self.args.num_lenses), device=x.device) > perspective_dropout_rate).float()

        stochastic_perspective_mask = self.check_psa(logits, stochastic_perspective_mask)
        masked_logits = logits + torch.log(stochastic_perspective_mask + self.epsilon)

        logits, soft_probs, hard_probs, selected_lenses \
            = self.topk_softmax(logits)

        masked_logits, masked_soft_probs, masked_hard_probs, masked_selected_lenses \
            = self.topk_softmax(masked_logits)
        
        top1_selected_lenses = selected_lenses[:, :, :1]  # shape: [batch_size, seq_length, 1]

        semantic_focus_mask = torch.stack([self.create_num_mask(top1_selected_lenses.squeeze(-1), num) for num in range(self.args.num_lenses)], dim=0)
        masked_semantic_focus_mask = torch.stack([self.create_num_mask(masked_selected_lenses[:,:,:1].squeeze(-1), num) for num in range(self.args.num_lenses)], dim=0)

        return logits, soft_probs, hard_probs, selected_lenses, semantic_focus_mask,  \
            masked_logits, masked_soft_probs, masked_hard_probs, masked_selected_lenses, masked_semantic_focus_mask

class PRISMLayer(nn.Module):
    def __init__(self, args, lens_model):
        super(PRISMLayer, self).__init__()
        self.args = args
        self.dim = args.hidden_size
        self.num_lenses = args.num_lenses
        self.lens = lens_model
        self.mixture_of_lenses = nn.ModuleList([self.lens for _ in range(self.num_lenses)])
        self.softmax = nn.Softmax(dim=-1)
        self.router = SemanticAnchorRouter(args)
        self.dropout = nn.Dropout(args.hidden_dropout_prob)
        self.layer_norm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.prism_ffn_layer = FFN(args)
        self.lens_value_layer = nn.Linear(args.hidden_size, args.hidden_size)   

    def forward(self, x, attention_mask, first_attmap, epoch, first_value_layer, type='train'):
        batch, seq_len, hidden_size = x.size()

        router_logits, soft_probs, hard_probs, selected_lens, semantic_focus_mask, \
            masked_logits, masked_soft_probs, masked_hard_probs, masked_selected_lenses, masked_semantic_focus_mask \
            = self.router(x, epoch, type) # [batch_size, seq_length, num_lenses]
        
        lens_outputs = []
            
        for i, lens in enumerate(self.mixture_of_lenses):
            lens_output = lens(x, attention_mask, semantic_focus_mask[i], first_attmap, first_value_layer)
            lens_outputs.append(lens_output)


        lens_outputs = torch.stack(lens_outputs, dim=0)  # shape: [num_lenses, batch_size, seq_length, dim]
        lens_outputs = lens_outputs.permute(1, 2, 0, 3)  # shape: [batch_size, seq_length, num_lenses, dim]
        selected_lens_output = torch.gather(
            lens_outputs,
            dim=2,
            index=selected_lens.unsqueeze(-1).expand(-1, -1, -1, hidden_size)
        )  # shape: [batch_size, seq_length, k, dim]

        probs = soft_probs
        masked_probs = masked_soft_probs

        selected_probs = torch.gather(
            probs,
            dim=2,
            index=selected_lens
        )
        selected_probs = F.softmax(selected_probs, dim=-1)
        selected_probs = selected_probs.unsqueeze(-1).expand(-1, -1, -1, self.args.hidden_size)
        selected_lens_output = (selected_probs* selected_lens_output).sum(dim=2)  # shape: [batch_size, seq_length, dim]
        hidden_states = self.prism_ffn_layer(selected_lens_output)

        # Masked lens
        masked_lens_outputs = []
        
        masked_x = x

        for i, lens in enumerate(self.mixture_of_lenses):
            masked_lens_output = lens(masked_x, attention_mask, masked_semantic_focus_mask[i], first_attmap, first_value_layer)
            masked_lens_outputs.append(masked_lens_output)

        masked_lens_outputs = torch.stack(masked_lens_outputs, dim=0)  # shape: [num_lenses, batch_size, seq_length, dim]
        masked_lens_outputs = masked_lens_outputs.permute(1, 2, 0, 3)  # shape: [batch_size, seq_length, num_lenses, dim]
        
        masked_selected_lens_output = torch.gather(
            masked_lens_outputs,
            dim=2,
            index=masked_selected_lenses.unsqueeze(-1).expand(-1, -1, -1, hidden_size)
        )  # shape: [batch_size, seq_length, k, dim]
 
        selected_masked_probs = torch.gather(
            masked_probs,
            dim=2,
            index=masked_selected_lenses
        )
        # Perform weighted sum of the top-k lens outputs.
        selected_masked_probs = F.softmax(selected_masked_probs, dim=-1)
        selected_masked_probs = selected_masked_probs.unsqueeze(-1).expand(-1, -1, -1, self.args.hidden_size) 
        masked_selected_lens_output = (selected_masked_probs * masked_selected_lens_output).sum(dim=2)  # shape: [batch_size, seq_length, dim]
        masked_hidden_states = self.prism_ffn_layer(masked_selected_lens_output)
        
        return hidden_states, router_logits, lens_outputs, selected_lens, \
            masked_hidden_states
    