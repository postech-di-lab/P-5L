import os
import torch
import numpy as np
import random
from tqdm import tqdm
from scipy.sparse import csr_matrix
from torch.utils.data import Dataset, DataLoader, RandomSampler, SequentialSampler


class RecDataset(Dataset):
    def __init__(self, args, user_seq, mode='train'):
        self.args = args
        self.user_seq = []
        self.user_ids = []
        self.same_target_models = ['prism']
        self.max_len = args.max_seq_length
        self.mode = mode
        if mode == 'train':
            for user, seq in enumerate(user_seq):
                iids = seq[-(self.max_len+2):-2]
                for i in range(len(iids)):
                    self.user_seq.append(iids[:i+1])
                    self.user_ids.append(user)

        elif mode == 'valid':
            for seq in user_seq:
                self.user_seq.append(seq[:-1])
        else:
            self.user_seq = user_seq

        if (self.args.model_name in self.same_target_models) and (self.mode == 'train'):
            if os.path.exists(self.args.same_target_index_file):
                self.same_target_index = np.load(args.same_target_index_file, allow_pickle=True)
            else:
                self.same_target_index = self.get_same_target_index()
                self.same_target_index = np.array(self.same_target_index, dtype=object)
                np.save(args.same_target_index_file, self.same_target_index)

    def get_same_target_index(self):
        num_items = max([max(v) for v in self.user_seq]) + 2
        same_target_index = [[] for _ in range(num_items)]

        user_seq = self.user_seq[:]
        tmp_user_seq = []
        for i in tqdm(range(1, num_items), desc='Generate Same Target Index for DuoRec'):
            for j in range(len(user_seq)):
                if user_seq[j][-1] == i:
                    same_target_index[i].append(user_seq[j])
                else:
                    tmp_user_seq.append(user_seq[j])
            user_seq = tmp_user_seq
            tmp_user_seq = []
        return same_target_index
    
    def __len__(self):
        return len(self.user_seq)
    
    def __getitem__(self, idx):
        seq = self.user_seq[idx]
        input_ids = seq[:-1]
        target = seq[-1]

        seq_set = set(seq)
        neg_target = neg_sample(seq_set,self.args.item_size)

        pad_len = self.max_len - len(input_ids)
        input_ids = [0] * pad_len + input_ids
        input_ids = input_ids[-self.max_len:]
        assert len(input_ids) == self.max_len


        if self.mode in ['valid', 'test']:
            cur_tensors = (
                torch.tensor(idx, dtype=torch.long),
                torch.tensor(input_ids, dtype=torch.long),
                torch.tensor(target, dtype=torch.long)
            )
        else:
            if self.args.model_name in self.same_target_models:
                same_target_seqs = self.same_target_index[target]
                same_target_seq = random.choice(same_target_seqs)
                keep_random = False
                for i in range(len(same_target_seqs)):
                    if same_target_seqs[0] != same_target_seqs[i]:
                        keep_random = True
                
                while keep_random and same_target_seq == seq: 
                    same_target_seq = random.choice(same_target_seqs)

                same_target_seq = same_target_seq[:-1]
                pad_len = self.max_len - len(same_target_seq)
                same_target_seq = [0] * pad_len + same_target_seq
                same_target_seq = same_target_seq[-self.max_len:]
                assert len(same_target_seq) == self.max_len

                cur_tensors = (
                    torch.tensor(self.user_ids[idx], dtype=torch.long),
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(target, dtype=torch.long),
                    torch.tensor(same_target_seq, dtype=torch.long),
                )
            else:
                cur_tensors = (
                    torch.tensor(self.user_ids[idx], dtype=torch.long),
                    torch.tensor(input_ids, dtype=torch.long),
                    torch.tensor(target, dtype=torch.long),
                    torch.tensor(neg_target, dtype=torch.long)
                )
        return cur_tensors

def neg_sample(seq_set, item_size):
    item = random.randint(1, item_size-1)
    while item in seq_set:
        item = random.randint(1, item_size-1)
    return item

def get_seq_dic(args):

    args.data_file = args.data_dir + args.data_name + '.txt'

    lines = open(args.data_file, 'r').readlines()
    user_seq = []
    item_set = set()
    for line in lines:
        user_id, seq = line.strip().split(' ', 1)

        seq = seq.split(' ')
        seq = [int(item) for item in seq]
        user_seq.append(seq)
        item_set = item_set | set(seq)
        
    seq_dic = {'user_seq':user_seq, 'num_users':len(lines), 'num_items':max(item_set)}

    return seq_dic

def get_dataloader(args,seq_dic):
    train_dataset = RecDataset(args, seq_dic['user_seq'], mode='train')
    train_sampler = RandomSampler(train_dataset)
    # train_sampler = SequentialSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size)

    eval_dataset = RecDataset(args, seq_dic['user_seq'], mode='valid')
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size)

    test_dataset = RecDataset(args, seq_dic['user_seq'], mode='test')
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size)

    return train_dataloader, eval_dataloader, test_dataloader

def generate_rating_matrix_valid(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-2]: #
            row.append(user_id)
            col.append(item)
            data.append(1)

    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items))

    return rating_matrix

def generate_rating_matrix_test(user_seq, num_users, num_items):
    # three lists are used to construct sparse matrix
    row = []
    col = []
    data = []
    for user_id, item_list in enumerate(user_seq):
        for item in item_list[:-1]: #
            row.append(user_id)
            col.append(item)
            data.append(1)

    row = np.array(row)
    col = np.array(col)
    data = np.array(data)
    rating_matrix = csr_matrix((data, (row, col)), shape=(num_users, num_items))

    return rating_matrix

def get_rating_matrix(data_name, seq_dic, max_item):
    
    num_items = max_item + 1
    valid_rating_matrix = generate_rating_matrix_valid(seq_dic['user_seq'], seq_dic['num_users'], num_items)
    test_rating_matrix = generate_rating_matrix_test(seq_dic['user_seq'], seq_dic['num_users'], num_items)

    return valid_rating_matrix, test_rating_matrix