import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import torch
import time
from utils import *
current_dir = os.path.dirname(__file__)
sys.path.append(current_dir)
from arch.dlinear import *
from arch.iTransformer import *
from arch.xPatch import *

def get_network(args, model=None):
    torch.random.manual_seed(int(time.time() * 1000) % 100000)

    if model is not None:
        original_model = args.model
        args.model = model

    if args.model == 'DLinear':
        net = DLinear()
    elif args.model == 'iTransformer':
        net = iTransformer(args)
    elif args.model == 'xPatch':
        net = xPatch(args)

    
    if model is not None:
        args.model = original_model
        
    return net
