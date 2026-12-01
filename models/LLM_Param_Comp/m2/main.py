import os
import argparse

import torch
import wandb
import numpy as np
import time
from model import MODEL_DICT
from utils import set_seed, set_logger, EarlyStopping, get_local_time, load_hyperparameters
from dataset import RecDataset, get_dataloader, get_seq_dic, get_rating_matrix
from trainer import Trainer
import torch.nn.functional as F

def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    args.train_name = f'{args.model_name}_{args.data_name}_{args.cl_tau}_{args.lmd_aux}_{get_local_time()}'
    if args.wandb:
        wandb.init(project=f"{args.model_name}_{args.data_name}_{args.wandb_suffix}", name=args.train_name, config=args)
    else:
        wandb.init(mode="disabled")
    folder_path = f'{args.output_dir}{args.model_name}_{args.data_name}/'
    if not os.path.exists(folder_path):
        os.makedirs(folder_path)
    log_path = os.path.join(folder_path, args.train_name + '.log')
    logger = set_logger(log_path)
    
    set_seed(args.seed)
    if not hasattr(args, 'checkpoint_path'):
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)
        args.checkpoint_path = os.path.join(folder_path, args.train_name + '.pt')
    
    args.same_target_index_file = os.path.join(args.data_dir, args.data_name+'_same_target.npy')
    seq_dic= get_seq_dic(args)
    args.num_users = seq_dic['num_users'] + 1
    args.item_size = seq_dic['num_items'] + 1
    train_dataloader, eval_dataloader, test_dataloader = get_dataloader(args, seq_dic)
    
    model = MODEL_DICT[args.model_name.lower()](args=args)
    
    args.contrastive_learning = args.model_name.lower() in ['prism']
    logger.info(str(args))
    trainer = Trainer(model, train_dataloader, eval_dataloader, test_dataloader, args, logger)
    
    args.valid_rating_matrix, args.test_rating_matrix = get_rating_matrix(args.data_name, seq_dic, seq_dic['num_items'])

    if args.do_eval:
        print("Evaluation mode")
        model.eval()
        
        if args.checkpoint_path is None:
            args.checkpoint_path = os.path.join(args.load_del + '.pt')
        trainer.load(args.checkpoint_path)
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        logger.info(f"Load model from {args.checkpoint_path} for test!")
        
        scores, result_info = trainer.test(0)
        args.checkpoint_path = os.path.join(args.output_dir, args.train_name + '.pt')

    else:
        early_stopping = EarlyStopping(args.checkpoint_path, logger=logger, patience=args.patience, verbose=True)
        for epoch in range(args.epochs):

            trainer.train(epoch)
            scores, _ = trainer.valid(epoch)
            early_stopping(np.array(scores[-1:]), trainer.model)
            if early_stopping.early_stop:
                logger.info("Early stopping")
                break

        logger.info("---------------Test Score---------------")
        time.sleep(10)
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        scores, result_info = trainer.test(0)
        test_log_dict = {
            'Hit@5' : scores[2],
            'Hit@10' : scores[4],
            'Hit@20' : scores[6],
            'NDCG@5' : scores[3],
            'NDCG@10' : scores[5],
            'NDCG@20' : scores[7],
        }
        wandb.log(test_log_dict)

    logger.info(args.train_name)
    logger.info(result_info)



if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--config_only', action='store_true', help="Only output config structure")

    known_args, unknown_args = parser.parse_known_args()

    parsed_args = {}
    for i in range(0, len(unknown_args), 2):
        key = unknown_args[i].lstrip('--')
        value = unknown_args[i+1]
        try:
            value = eval(value)
        except:
            pass
        parsed_args[key] = value

    class Args:
        def __init__(self, **entries):
            self.__dict__.update(entries)

        def __str__(self):
            max_len = max(len(k) for k in self.__dict__)
            return "\n".join([f"{k.ljust(max_len)} : {v}" for k, v in sorted(self.__dict__.items())])

    args = Args(**parsed_args)

    main(args)
    # main()