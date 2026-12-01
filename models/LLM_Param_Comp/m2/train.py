
from itertools import product
from dataclasses import dataclass, asdict
import os
import datetime

def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime('%b-%d-%Y_%H-%M-%S')
    return cur

search_space = {
    'model_name' : ['prism'],
    'data_name' : ['beauty'],
    'cl_tau': [0.0],
    'lmd_aux': [0.0],
    #
    'do_eval'   : [False], # True , False
    # 'checkpoint_path' : ['./checkpoint/beauty/checkpoint.pt'],
    #
    'epochs': [300],
    'patience': [10],
    #
    'num_lenses': [4],
    'training_k': [4],
    'infer_k': [4],
    'perspective_dropout': [0.25],
    #
    'seed': [42],
    'gpu_id': [1],
    #
}


@dataclass
class Params:
    #PATH
    output_dir: str = './output/'
    data_dir: str = './data/processed/'

    # MODEL
    batch_size: int = 256
    hidden_size: int = 64
    inner_size: int = 256
    act_fn: str = 'gelu'
    max_seq_length: int = 50
    num_attention_heads: int = 2
    num_hidden_layers: int = 2
    hidden_dropout_prob: float = 0.5
    attn_dropout_prob: float = 0.5

    # TRAIN
    epochs: int = 300
    initializer_range: float = 0.02
    layer_norm_eps: float = 1e-12
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    lr: float = 0.001
    weight_decay: float = 0.0
    do_eval: bool = False
    seed: int = 42
    patience: int = 10
    loss: str = 'ce'

    # PRISM
    perspective_dropout: float = 0.25

    # ETC
    sim: str = 'dot'
    log_freq: int = 1

    # WANDB
    wandb: bool = False
    wandb_desc: str = "."
    wandb_suffix: str = '.'

def get_fixed_params():
    return asdict(Params())

def generate_sbatch_script(shared_args, sweep_args):
    keys, value_lists = zip(*sweep_args.items())
    all_combinations = product(*value_lists)
    data_name = sweep_args['data_name']
    script_lines = [f"#!/bin/bash",
                    ""]
    
    for values in all_combinations:
        combo_dict = dict(zip(keys, values))
        args_line = " ".join([f"--{k} {v}" for k, v in zip(keys, values)])
        shared_line = " ".join([f"--{k} {v}" for k, v in shared_args.items()])
        cmd = f"python main.py {shared_line} {args_line}"
        script_lines.append(cmd)
        script_lines.append("echo 'Finished one config.'")
        script_lines.append("sleep 10")
        break

    return "\n".join(script_lines)

if __name__ == '__main__':
    os.makedirs("search_scripts", exist_ok=True)
    shared_args = get_fixed_params()

    data_name = search_space['data_name'][0]
    model_name = search_space['model_name'][0]
    script = generate_sbatch_script(shared_args, search_space)
    scripts_path = f"search_scripts/{model_name}_{data_name}_{get_local_time()}.slurm"

    with open(scripts_path, "w") as f:
        f.write(script)

    print(f"[✓] Created sbatch file: {scripts_path}")
    os.system(f"sh {scripts_path}")