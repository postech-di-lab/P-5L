import copy
import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F

from model.prism_moe import PRISMLayer

class FeedForward(nn.Module):

    def __init__(self,args):
        super(FeedForward, self).__init__()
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
    
class MultiHeadAttention(nn.Module):

    def __init__(self,args):
        super(MultiHeadAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads)
            )
        self.args = args
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.query = nn.Linear(args.hidden_size, self.all_head_size)
        self.key = nn.Linear(args.hidden_size, self.all_head_size)
        self.value = nn.Linear(args.hidden_size, self.all_head_size)
        
        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(args.attn_dropout_prob)
        
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
    
    def transpose_for_scores(self, x):
        # [batch_size seq_len hidden_size] => [batch_size num_attention_heads seq_len attention_head_size]
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, input_tensor, attention_mask):            
        mixed_query_layer = self.query(input_tensor)
        mixed_key_layer = self.key(input_tensor)
        mixed_value_layer = self.value(input_tensor)

        query_layer = self.transpose_for_scores(mixed_query_layer)
        key_layer = self.transpose_for_scores(mixed_key_layer)
        value_layer = self.transpose_for_scores(mixed_value_layer)
        
        attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
        attention_scores = attention_scores / math.sqrt(self.attention_head_size)

        attention_map = attention_scores
        attention_scores = attention_scores + attention_mask

        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)
        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)

        return hidden_states, attention_map

class PerspectiveGuidedAttention(nn.Module):
    def __init__(self,args):
        super(PerspectiveGuidedAttention, self).__init__()
        if args.hidden_size % args.num_attention_heads != 0:
            raise ValueError(
                "The hidden size (%d) is not a multiple of the number of attention "
                "heads (%d)" % (args.hidden_size, args.num_attention_heads)
            )
        self.args = args
        self.num_attention_heads = args.num_attention_heads
        self.attention_head_size = int(args.hidden_size / args.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        
        self.softmax = nn.Softmax(dim=-1)
        self.attn_dropout = nn.Dropout(args.attn_dropout_prob)
        
        self.dense = nn.Linear(args.hidden_size, args.hidden_size)
        self.LayerNorm = nn.LayerNorm(args.hidden_size, eps=args.layer_norm_eps)
        self.out_dropout = nn.Dropout(args.hidden_dropout_prob)
        self.epsilon = 1e-24
        self.fusion_lmd = nn.Parameter(torch.FloatTensor([0.5]), requires_grad=True)

    def transpose_for_scores(self, x):
        # [batch_size seq_len hidden_size] => [batch_size num_attention_heads seq_len attention_head_size]
        new_x_shape = x.size()[:-1] + (self.num_attention_heads, self.attention_head_size)
        x = x.view(*new_x_shape)
        return x.permute(0, 2, 1, 3)
    
    def forward(self, input_tensor, attention_mask, semantic_focus_mask, first_attmap, value_layer=None):
        mixed_value_layer = value_layer(input_tensor)

        value_layer = self.transpose_for_scores(mixed_value_layer)

        attention_scores = first_attmap

        # Relational Signal Boosting
        final_mask = semantic_focus_mask.unsqueeze(1).expand(-1, attention_scores.shape[1], -1, -1)  # [B, H, L, L]
        masked_scores = attention_scores * final_mask  # [B, H, L, L]
        masked_scores = masked_scores.mean(dim=(3)).unsqueeze(-1).expand(-1,-1,-1,self.args.max_seq_length) # [B, H, L, L]
        masked_scores = masked_scores * final_mask
        attention_scores = attention_scores + torch.exp(self.fusion_lmd * masked_scores)

        attention_scores = attention_scores + attention_mask
        attention_probs = nn.Softmax(dim=-1)(attention_scores)
        attention_probs = self.attn_dropout(attention_probs)

        context_layer = torch.matmul(attention_probs, value_layer)
        context_layer = context_layer.permute(0, 2, 1, 3).contiguous()
        new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
        context_layer = context_layer.view(*new_context_layer_shape)

        hidden_states = self.dense(context_layer)
        hidden_states = self.out_dropout(hidden_states)
        hidden_states = self.LayerNorm(hidden_states + input_tensor)
        
        return hidden_states
    
### Vanilla Transformer Layer ###
class Layer(nn.Module):
    def __init__(self, args):
        super(Layer, self).__init__()
        self.args = args
        self.attention_layer = MultiHeadAttention(args)
        self.feed_forward = FeedForward(args)

    def forward(self, hidden_states, attention_mask):
        layer_output, attention_map = self.attention_layer(hidden_states, attention_mask)
        feedforward_output = self.feed_forward(layer_output)

        return feedforward_output, attention_map
    
### PRISM Layer ###
class PerspectiveLens(nn.Module):
    def __init__(self, args):
        super(PerspectiveLens, self).__init__()
        self.args = args
        self.pga_layer = PerspectiveGuidedAttention(args)

    def forward(self, hidden_states, attention_mask, semantic_focus_mask, first_attmap, value_layer=None):

        layer_output \
            = self.pga_layer(hidden_states, attention_mask, semantic_focus_mask, first_attmap, value_layer)
        return layer_output
        
    

class PRISMEncoder(nn.Module):
    def __init__(self, args):
        super(PRISMEncoder, self).__init__()
        self.args = args
        layer = Layer(args)
        perspective_lens = PerspectiveLens(args)
        last_layer = Layer(args)

        prism_layer = PRISMLayer(args, lens_model = perspective_lens)
        
        self.first_layer = copy.deepcopy(layer)
        self.prism_layer = copy.deepcopy(prism_layer)
        self.last_layer = copy.deepcopy(last_layer)

    def forward(self, hidden_states, attention_mask, epoch, type='train'):
        first_hidden_states, first_attmap \
            = self.first_layer(hidden_states, attention_mask)
        
        value_layer = self.first_layer.attention_layer.value

        if not self.args.do_eval:
            prism_hidden_states, router_logits, lens_output, selected_lens,\
                    masked_hidden_states\
                = self.prism_layer(first_hidden_states, attention_mask, first_attmap, epoch, value_layer, type)
            
            last_hidden_states, _ \
                = self.last_layer(prism_hidden_states, attention_mask)
            
            masked_hidden_states, *_ \
                = self.last_layer(masked_hidden_states, attention_mask)
            
            return last_hidden_states, router_logits, lens_output, selected_lens, masked_hidden_states, prism_hidden_states

        
        else:
            prism_hidden_states, router_logits, lens_output, selected_lens,\
                masked_hidden_states\
            = self.prism_layer(first_hidden_states, attention_mask, first_attmap, epoch, value_layer, type)
            
            last_hidden_states, _ \
                = self.last_layer(prism_hidden_states, attention_mask)
            
            masked_hidden_states, *_ \
                = self.last_layer(masked_hidden_states, attention_mask)
            
        
            return last_hidden_states, router_logits, lens_output, selected_lens, masked_hidden_states, prism_hidden_states
