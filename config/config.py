import os
import numpy as np
from easydict import EasyDict as edict

__C = edict()
cfg = __C

__C.DATASET = edict()
__C.DATASET.NUM_CLASSES = 65
__C.DATASET.DATAROOT = r'D:\PyTorch\Pycharm\MSMT\DDCC\experiments\dataset\Office-Home'
__C.DATASET.SOURCE_NAMES = ['Art', 'Product']
__C.DATASET.TARGET_NAMES = ['Clipart', 'RealWorld']
__C.DATASET.TARGET_NAME = 'Art_Product_to_Clipart_RealWorld'
__C.DATASET.IS_MSMT = True

__C.MODEL = edict()
__C.MODEL.FEATURE_EXTRACTOR = 'resnet50'
__C.MODEL.FC_HIDDEN_DIMS = ()
__C.MODEL.PRETRAINED_WEIGHTS = 'ResNet50_Weights'

__C.DATA_TRANSFORM = edict()
__C.DATA_TRANSFORM.RESIZE_OR_CROP = 'resize_and_crop'
__C.DATA_TRANSFORM.LOADSIZE = 256
__C.DATA_TRANSFORM.FINESIZE = 224
__C.DATA_TRANSFORM.FLIP = True
__C.DATA_TRANSFORM.NORMALIZE_MEAN = (0.485, 0.456, 0.406)
__C.DATA_TRANSFORM.NORMALIZE_STD = (0.229, 0.224, 0.225)

__C.TRAIN = edict()
__C.TRAIN.SOURCE_BATCH_SIZE = 18
__C.TRAIN.TARGET_CLASS_BATCH_SIZE = 3
__C.TRAIN.SOURCE_CLASS_BATCH_SIZE = 3
__C.TRAIN.NUM_SELECTED_CLASSES = 4
__C.TRAIN.DROPOUT_RATIO = (0.0,)
__C.TRAIN.BASE_LR = 0.001
__C.TRAIN.MOMENTUM = 0.9
__C.TRAIN.LR_MULT = 10
__C.TRAIN.OPTIMIZER = 'SGD'
__C.TRAIN.WEIGHT_DECAY = 0.0005
__C.TRAIN.LR_SCHEDULE = 'inv'
__C.TRAIN.MAX_ITERATIONS = 20000
__C.TRAIN.MIN_SN_PER_CLASS = 3
__C.TRAIN.LOGGING = True
__C.TRAIN.TEST_INTERVAL = 200
__C.TRAIN.PSEUDO_LABEL_UPDATE_INTERVAL = 200

__C.TRAIN.RANDOM_ALIGNMENT = True
__C.TRAIN.PATH_RESAMPLE_INTERVAL = 1
__C.TRAIN.FIXED_PATH_COUNT = 3

__C.INV = edict()
__C.INV.ALPHA = 0.001
__C.INV.BETA = 0.75

__C.CLUSTERING = edict()
__C.CLUSTERING.TARGET_BATCH_SIZE = 100
__C.CLUSTERING.SOURCE_BATCH_SIZE = 100
__C.CLUSTERING.TARGET_DATASET_TYPE = 'SingleDataset'
__C.CLUSTERING.FEAT_KEY = 'feat'
__C.CLUSTERING.PSEUDO_LABEL_THRESHOLD = 0.72
__C.CLUSTERING.CONFIDENCE_MARGIN = 0.72

__C.CC = edict()
__C.CC.KERNEL_NUM = (5, 5)
__C.CC.KERNEL_MUL = (2, 2)
__C.CC.ALIGNMENT_FEAT_KEYS = ['feat', 'probs']
__C.CC.INTRA_ONLY = False
__C.CC.TOTAL_LOSS_WEIGHT = 0.2
__C.CC.WEIGHT_SCHEDULE_TYPE = 'dynamic_weights'
__C.CC.SOFTMAX_TEMPERATURE = 2.0
__C.CC.INTRA_TEMPERATURE = 4.0
__C.CC.INTER_TEMPERATURE = 6.0

__C.PSEUDO_DOMAIN = edict()
__C.PSEUDO_DOMAIN.NUM_DOMAINS = 2
__C.PSEUDO_DOMAIN.CLASSES_PER_DOMAIN = 2

__C.TEST = edict()
__C.TEST.BATCH_SIZE = 30
__C.TEST.DATASET_TYPE = 'SingleDataset'
__C.TEST.DOMAIN = ''

__C.WEIGHTS = ''
__C.RESUME = ''
__C.EVAL_METRIC = "accuracy"
__C.EXP_NAME = 'exp'
__C.SAVE_DIR = r'D:\PyTorch\Pycharm\MSMT\DDCC\experiments\results\Office-Home'
__C.SEED = 42
__C.NUM_WORKERS = 4
__C.NUM_WORKERS_INIT = 2
__C.NUM_WORKERS_CLUSTERING = 6

__C.DATALOADER_PREFETCH_FACTOR = 6
__C.DATALOADER_PERSISTENT_WORKERS = True
__C.DATALOADER_PIN_MEMORY = True

def _merge_a_into_b(a, b):
    if type(a) is not edict:
        return

    for k in a:
        v = a[k]
        if k not in b:
            raise KeyError('{} is not a valid config key'.format(k))
        old_type = type(b[k])
        if old_type is not type(v):
            if isinstance(b[k], np.ndarray):
                v = np.array(v, dtype=b[k].dtype)
            else:
                raise ValueError(('Type mismatch ({} vs. {}) '
                                'for config key: {}').format(type(b[k]),
                                                            type(v), k))
        if type(v) is edict:
            try:
                _merge_a_into_b(a[k], b[k])
            except:
                print('Error under config key: {}'.format(k))
                raise
        else:
            b[k] = v

def cfg_from_file(filename):
    import yaml
    with open(filename, 'r', encoding='utf-8') as f:
        yaml_cfg = edict(yaml.load(f, Loader=yaml.FullLoader))
    _merge_a_into_b(yaml_cfg, __C)

def cfg_from_list(cfg_list):
    from ast import literal_eval
    assert len(cfg_list) % 2 == 0
    for k, v in zip(cfg_list[0::2], cfg_list[1::2]):
        key_list = k.split('.')
        d = __C
        for subkey in key_list[:-1]:
            assert subkey in d
            d = d[subkey]
        subkey = key_list[-1]
        assert subkey in d
        try:
            value = literal_eval(v)
        except:
            value = v
        d[subkey] = value