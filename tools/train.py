import torch
import argparse
import os
import numpy as np
import random
from torch.backends import cudnn
from model import model
from config.config import cfg, cfg_from_file, cfg_from_list
from prepare_data import *

try:
    from torchvision.models import (
        ResNet50_Weights, ResNet18_Weights, ResNet34_Weights,
        ResNet101_Weights, ResNet152_Weights
    )
    WEIGHTS_AVAILABLE = True
except ImportError:
    WEIGHTS_AVAILABLE = False


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    cudnn.deterministic = True
    cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description='Train script.')
    parser.add_argument('--weights', dest='weights',
                        help='initialize with specified model parameters',
                        default=None, type=str)
    parser.add_argument('--resume', dest='resume',
                        help='initialize with saved solver status',
                        default=None, type=str)
    parser.add_argument('--cfg', dest='cfg_file',
                        help='optional config file',
                        default=r'D:\PyTorch\Pycharm\MSMT\DDCC\experiments\config\Office-Home\Art_Product_to_Clipart_RealWorld.yaml', type=str)
    parser.add_argument('--set', dest='set_cfgs',
                        help='set config keys', default=None,
                        nargs=argparse.REMAINDER)
    parser.add_argument('--method', dest='method',
                        help='set the method to use', 
                        default='MSMT_DDCC', type=str)
    parser.add_argument('--exp_name', dest='exp_name',
                        help='the experiment name', 
                        default='', type=str)
    parser.add_argument('--seed', dest='seed',
                        help='random seed for reproducibility (overrides config file)',
                        default=None, type=int)

    args = parser.parse_args()
    return args

def train(args): 
    if args.method == 'MSMT_DDCC':
        from solver.ddcc_solver import DDCC_Solver as Solver
        dataloaders = prepare_data_MSMT_DDCC()
    else:
        raise NotImplementedError("Currently don't support the specified method: %s. "
                                  "Only 'MSMT_DDCC' is supported." % args.method)

    model_state_dict = None
    resume_dict = None
    pretrained_weights = None

    if cfg.RESUME != '':
        resume_dict = torch.load(cfg.RESUME)
        model_state_dict = resume_dict['model_state_dict']
    elif cfg.WEIGHTS != '':
        param_dict = torch.load(cfg.WEIGHTS)
        model_state_dict = param_dict['weights']
    else:
        if WEIGHTS_AVAILABLE and hasattr(cfg.MODEL, 'PRETRAINED_WEIGHTS'):
            weights_name = cfg.MODEL.PRETRAINED_WEIGHTS
            if weights_name and '.' in weights_name:
                weights_class, weights_type = weights_name.split('.')
                weights_map = {
                    'ResNet18_Weights': ResNet18_Weights,
                    'ResNet34_Weights': ResNet34_Weights,
                    'ResNet50_Weights': ResNet50_Weights,
                    'ResNet101_Weights': ResNet101_Weights,
                    'ResNet152_Weights': ResNet152_Weights,
                }
                if weights_class in weights_map:
                    pretrained_weights = getattr(weights_map[weights_class], weights_type)

    net = model.ddcc_net(
        num_classes=cfg.DATASET.NUM_CLASSES,
        state_dict=model_state_dict,
        feature_extractor=cfg.MODEL.FEATURE_EXTRACTOR,
        weights=pretrained_weights,
        dropout_ratio=cfg.TRAIN.DROPOUT_RATIO,
        fc_hidden_dims=cfg.MODEL.FC_HIDDEN_DIMS
    )

    net = torch.nn.DataParallel(net)
    if torch.cuda.is_available():
        net.cuda()

    train_solver = Solver(net, dataloaders, resume=resume_dict)
    train_solver.solve()

if __name__ == '__main__':
    args = parse_args()

    if args.cfg_file is not None:
        cfg_from_file(args.cfg_file)
    if args.set_cfgs is not None:
        cfg_from_list(args.set_cfgs)

    if args.resume is not None:
        cfg.RESUME = args.resume 
    if args.weights is not None:
        cfg.WEIGHTS = args.weights
    if args.exp_name is not None:
        cfg.EXP_NAME = args.exp_name

    if args.seed is not None:
        seed = args.seed
    elif hasattr(cfg, 'SEED') and cfg.SEED is not None:
        seed = cfg.SEED
    else:
        seed = 42
    set_random_seed(seed)

    cfg.SAVE_DIR = os.path.join(cfg.SAVE_DIR, cfg.EXP_NAME)

    train(args)
