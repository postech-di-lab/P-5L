import copy
import random
import wandb
import torch
import torch.nn as nn
import torch.nn.functional as F
from model.abstract_model import AbstractModel
from model.prism_modules import PRISMEncoder


class PRISM(AbstractModel):
    def __init__(self,args):
        super(PRISM, self).__init__(args)
        self.max_seq_length = args.max_seq_length
        self.num_lenses = args.num_lenses
        self.item_encoder = PRISMEncoder(args)
        self.apply(self.init_weights)
        self.epsilon = 1e-24
        self.nce_fct = nn.CrossEntropyLoss()

    def forward(self, item_seq, epoch, type='train'): # user_id = None
        extended_attention_mask = self.get_attention_mask(item_seq)
        sequence_embeddings = self.get_sequence_embedding(item_seq)
        item_encoded_layers, router_logits, lens_output, selected_lens,\
            masked_hidden_states, moe_hidden_states \
            = self.item_encoder(sequence_embeddings, extended_attention_mask, epoch, type)
        # lens_output = [B, L, K, D]
        return item_encoded_layers, router_logits, lens_output, selected_lens, \
                masked_hidden_states, moe_hidden_states
        
    
    def cal_ccl_loss(self, lens_outputs, router_logits, answers, temperature=1.0):
        B, L, K, D = lens_outputs.shape
        num_items, D_item = self.item_embeddings.weight.shape
        assert D == D_item, "hidden_dim must match"

        router_probs = F.softmax(router_logits, dim=-1)
        sampled_item_ids = answers.unsqueeze(0).expand(B,-1)
        
        sampled_item_embeddings = self.item_embeddings(sampled_item_ids).squeeze(0) # [B, L, Samples, D]
        logits = torch.einsum('blkd,bnd->blkn', lens_outputs, sampled_item_embeddings)  # [B, L, K, N]
        logits = logits / temperature

        probs = F.softmax(logits, dim=-1).detach()  # [B, L, K, N]
        log_probs = F.log_softmax(logits, dim=-1)   # [B, L, K, N]

        log_probs_i = log_probs.unsqueeze(3)  # [B, L, K, 1, N]
        probs_j = probs.unsqueeze(2)          # [B, L, 1, K, N]

        kl_ij = (probs_j * (torch.log(probs_j) - log_probs_i)).sum(dim=-1)  # [B, L, K, K]
        sym_kl = (kl_ij + kl_ij.transpose(2, 3)) / 2

        mask = 1.0 - torch.eye(K, device=lens_outputs.device).unsqueeze(0).unsqueeze(0)  # [1, 1, K, K]
        sym_kl = sym_kl * mask

        p_i = router_probs.unsqueeze(3)  # [B, L, K, 1]
        p_j = router_probs.unsqueeze(2)  # [B, L, 1, K]
        weight = (p_i * p_j) / (p_i + p_j + self.epsilon)
        weight = weight * mask

        weighted_kl = (weight * sym_kl).sum(dim=(1, 2, 3)) / (mask.sum(dim=(1, 2, 3)) + self.epsilon)  # [B, L]

        loss = weighted_kl.sum() * (temperature ** 2)

        return loss
    
    def cal_spcl_loss(self, anchor_seq, pos_seq):

        nce_logits, nce_labels = self.info_nce(anchor_seq, pos_seq, self.args.cl_tau, anchor_seq.size()[0], sim=self.args.sim)
        spcl_loss = self.nce_fct(nce_logits, nce_labels)

        return spcl_loss
    
    def calculate_loss(self, item_seq, answers, same_target_seq, epoch):
        
        loss = torch.tensor(0.0, device=item_seq.device)

        gated_sequence_output, router_logits, lens_output,selected_lens,\
                masked_hidden_states, moe_hidden_states\
            = self.forward(item_seq, epoch)
        
        gated_sequence_embedding = gated_sequence_output[:, -1, :]
        
        test_item_emb = self.item_embeddings.weight # [item_num hidden_size]
        logits = torch.matmul(gated_sequence_embedding, test_item_emb.transpose(0, 1)) # [batch item_num]
        main_loss = nn.CrossEntropyLoss()(logits, answers)

        _, _, _,_,\
            same_masked_seq, _ = self.forward(same_target_seq, epoch, type='train')
        
        spcl_loss = self.cal_spcl_loss(masked_hidden_states, same_masked_seq)
        ccl_loss = self.cal_ccl_loss(lens_output, router_logits, answers)

        loss += (
            main_loss \
            + self.args.lmd_aux * (spcl_loss + ccl_loss)
        )
        return loss
    
    def predict(self, item_seq, epoch, type='test'):

        item_encoded_layers, *_ = self.forward(item_seq, epoch, type=type)
        gated_sequence_output = item_encoded_layers[:, -1, :]

        return gated_sequence_output

    
    def info_nce(self,z_i,z_j,temp,batch_size, sim='dot'):
        N = 2 * batch_size
        z = torch.cat((z_i, z_j), dim=0)
        z = z[:,-1,:]

        if sim == 'dot':
            sim = torch.mm(z, z.T) / temp
        elif sim == 'cos':
            sim = nn.functional.cosine_similarity(z.unsqueeze(1), z.unsqueeze(0), dim=2) / temp

        sim_i_j = torch.diag(sim, batch_size)
        sim_j_i = torch.diag(sim, -batch_size)

        positive_samples = torch.cat((sim_i_j, sim_j_i), dim=0).reshape(N, 1)

        mask = self.mask_correlated_samples(batch_size)
            
        negative_samples = sim[mask].reshape(N, -1)

        labels = torch.zeros(N).to(z.device).long()
        logits = torch.cat((positive_samples, negative_samples), dim=1)

        return logits, labels

    def mask_correlated_samples(self, batch_size):
        N = 2 * batch_size
        mask = torch.ones((N, N), dtype=bool)
        mask = mask.fill_diagonal_(0)
        for i in range(batch_size):
            mask[i, batch_size + i] = 0
            mask[batch_size + i, i] = 0
        return mask
