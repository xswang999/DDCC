import torch.utils.data
from . import single_dataset

class CustomDatasetDataLoader(object):
    def name(self):
        return 'CustomDatasetDataLoader'

    def __init__(self, dataset_type, train=None, batch_size=None, 
	dataset_root="", transform=None, classnames=None,
	paths=None, labels=None, num_workers=0, 
	prefetch_factor=None, persistent_workers=None, pin_memory=False, 
	drop_last=None, sampler=None, **kwargs):

        self.dataset = getattr(single_dataset, dataset_type)()
        self.dataset.initialize(root=dataset_root, 
                        transform=transform, classnames=classnames, 
			paths=paths, labels=labels, **kwargs)

        self.classnames = classnames
        self.batch_size = batch_size

        dataset_len = len(self.dataset)
        cur_batch_size = min(dataset_len, batch_size)
        assert cur_batch_size != 0, 'Batch size should be nonzero value.'
        
        if drop_last is None:
            drop_last = True if train else False
        if sampler is None:
            sampler = 'RandomSampler' if train else 'SequentialSampler'
        
        sampler_obj = getattr(torch.utils.data, sampler)(self.dataset)
        batch_sampler = torch.utils.data.BatchSampler(sampler_obj, 
	    			self.batch_size, drop_last)
        
        dataloader_kwargs = {
            'batch_sampler': batch_sampler,
            'num_workers': int(num_workers),
            'pin_memory': pin_memory
        }
        
        if int(num_workers) > 0:
            if prefetch_factor is not None:
                dataloader_kwargs['prefetch_factor'] = prefetch_factor
            if persistent_workers is not None:
                dataloader_kwargs['persistent_workers'] = persistent_workers
        
        self.dataloader = torch.utils.data.DataLoader(self.dataset, **dataloader_kwargs)

    def __iter__(self):
        return iter(self.dataloader)

    def __len__(self):
        return len(self.dataloader)


