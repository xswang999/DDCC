import os
import data.utils as data_utils
from data.custom_dataset_dataloader import CustomDatasetDataLoader
from data.class_aware_dataset_dataloader import ClassAwareDataLoader
from config.config import cfg

def prepare_data_MSMT_DDCC():
    dataloaders = {}
    train_transform = data_utils.get_transform(True)
    test_transform = data_utils.get_transform(False)

    source_names = cfg.DATASET.SOURCE_NAMES
    target_names = cfg.DATASET.TARGET_NAMES
    
    print(f"🎯 MSMT Data Preparation - Source Domains: {source_names}, Target Domains: {target_names}")
    
    with open(os.path.join(cfg.DATASET.DATAROOT, 'category.txt'), 'r') as f:
        classes = f.readlines()
        classes = [c.strip() for c in classes]
    assert(len(classes) == cfg.DATASET.NUM_CLASSES)

    for source in source_names:
        dataroot_S = os.path.join(cfg.DATASET.DATAROOT, source)
        batch_size = cfg.CLUSTERING.SOURCE_BATCH_SIZE
        dataset_type = 'SingleDataset'
        print('Building clustering_%s dataloader...' % source)
        dataloaders['clustering_' + source] = CustomDatasetDataLoader(
                dataset_root=dataroot_S, dataset_type=dataset_type,
                batch_size=batch_size, transform=train_transform,
                    train=False, num_workers=cfg.NUM_WORKERS_CLUSTERING,
                    prefetch_factor=cfg.DATALOADER_PREFETCH_FACTOR,
                    persistent_workers=cfg.DATALOADER_PERSISTENT_WORKERS,
                    pin_memory=cfg.DATALOADER_PIN_MEMORY,
                    classnames=classes,
                    drop_last=False,
                    sampler='SequentialSampler')

    for target in target_names:
        dataroot_T = os.path.join(cfg.DATASET.DATAROOT, target)
        batch_size = cfg.CLUSTERING.TARGET_BATCH_SIZE
        dataset_type = cfg.CLUSTERING.TARGET_DATASET_TYPE
        print('Building clustering_%s dataloader...' % target)
        dataloaders['clustering_' + target] = CustomDatasetDataLoader(
                    dataset_root=dataroot_T, dataset_type=dataset_type,
                    batch_size=batch_size, transform=train_transform,
                    train=False, num_workers=cfg.NUM_WORKERS_CLUSTERING,
                    prefetch_factor=cfg.DATALOADER_PREFETCH_FACTOR,
                    persistent_workers=cfg.DATALOADER_PERSISTENT_WORKERS,
                    pin_memory=cfg.DATALOADER_PIN_MEMORY,
                    classnames=classes,
                    drop_last=False,
                    sampler='SequentialSampler')

    dataset_type = 'CategoricalSTDataset'
    source_batch_size = cfg.TRAIN.SOURCE_CLASS_BATCH_SIZE
    target_batch_size = cfg.TRAIN.TARGET_CLASS_BATCH_SIZE
    print('Building multi-source categorical dataloader...')

    for source in source_names:
        dataroot_S = os.path.join(cfg.DATASET.DATAROOT, source)
        dataloaders['categorical_' + source] = ClassAwareDataLoader(
                    dataset_type=dataset_type, 
                    source_batch_size=source_batch_size, 
                    target_batch_size=target_batch_size, 
                    source_dataset_root=dataroot_S, 
                    transform=train_transform, 
                    classnames=classes, 
                    num_workers=cfg.NUM_WORKERS,
                    prefetch_factor=cfg.DATALOADER_PREFETCH_FACTOR,
                    persistent_workers=cfg.DATALOADER_PERSISTENT_WORKERS,
                    pin_memory=cfg.DATALOADER_PIN_MEMORY,
                    train=True,
                    drop_last=True, sampler='RandomSampler')

    print('Building multi-source random dataloader for CE loss...')
    
    batch_size = cfg.TRAIN.SOURCE_BATCH_SIZE
    dataset_type = 'SingleDataset'
    for source in source_names:
        dataroot_S = os.path.join(cfg.DATASET.DATAROOT, source)
        dataloaders['ce_' + source] = CustomDatasetDataLoader(
                    dataset_root=dataroot_S,
                    dataset_type=dataset_type,
                    batch_size=batch_size,
                    transform=train_transform,
                    train=True,
                    num_workers=cfg.NUM_WORKERS,
                    prefetch_factor=cfg.DATALOADER_PREFETCH_FACTOR,
                    persistent_workers=cfg.DATALOADER_PERSISTENT_WORKERS,
                    pin_memory=cfg.DATALOADER_PIN_MEMORY,
                    classnames=classes,
                    drop_last=True,
                    sampler='RandomSampler')

    batch_size = cfg.TEST.BATCH_SIZE
    dataset_type = cfg.TEST.DATASET_TYPE
    for target in target_names:
        dataroot_test = os.path.join(cfg.DATASET.DATAROOT, target)
        print('Building test_%s dataloader...' % target)
        dataloaders['test_' + target] = CustomDatasetDataLoader(
                        dataset_root=dataroot_test, dataset_type=dataset_type,
                        batch_size=batch_size, transform=test_transform,
                        train=False, num_workers=cfg.NUM_WORKERS_INIT,
                        prefetch_factor=cfg.DATALOADER_PREFETCH_FACTOR,
                        persistent_workers=cfg.DATALOADER_PERSISTENT_WORKERS,
                        pin_memory=cfg.DATALOADER_PIN_MEMORY,
                        classnames=classes,
                        drop_last=False,
                        sampler='SequentialSampler')
    
    print(f"\n✅ MSMT Data Loaders Created:")
    print(f"  - Source Domains: {len(source_names)}")
    print(f"  - Target Domains: {len(target_names)}")
    print(f"  - Clustering Loaders: {[f'clustering_{s}' for s in source_names + target_names]}")
    print(f"  - Test Loaders: {[f'test_{t}' for t in target_names]}\n")

    return dataloaders
