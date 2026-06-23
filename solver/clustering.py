import torch
from torch.nn import functional as F
from utils.utils import to_cuda
from math import ceil

class DIST(object):
    def __init__(self, dist_type='cos'):
        self.dist_type = dist_type 

    def get_dist(self, pointA, pointB, cross=False):
        return getattr(self, self.dist_type)(pointA, pointB, cross)

    def cos(self, pointA, pointB, cross):
        pointA = F.normalize(pointA, dim=1)
        pointB = F.normalize(pointB, dim=1)
        if not cross:
            return 0.5 * (1.0 - torch.sum(pointA * pointB, dim=1))
        else:
            NA = pointA.size(0)
            NB = pointB.size(0)
            assert(pointA.size(1) == pointB.size(1))
            return 0.5 * (1.0 - torch.matmul(pointA, pointB.transpose(0, 1)))

class MSMT_Clustering(object):

    def __init__(self, feat_key, pseudo_threshold=0.9, confidence_margin=0.05, dist_type='cos'):
        self.Dist = DIST(dist_type)
        self.feat_key = feat_key
        self.pseudo_threshold = pseudo_threshold
        self.confidence_margin = confidence_margin
        
        self.source_centers = {}
        self.pseudo_labels = {}
        self.pseudo_confidences = {}

    def set_msmt_centers(self, source_centers_dict):
        self.source_centers = source_centers_dict
        self.num_classes = list(source_centers_dict.values())[0].size(0)

    def generate_pseudo_labels(self, net, target_loader):
        import time
        import torch
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pseudo_label_start_time = time.perf_counter()
        
        target_features, target_paths, target_gt = self._collect_target_features(net, target_loader)
        
        self.samples = {
            'feature': target_features,
            'data': target_paths,
            'gt': target_gt
        }
        
        source_predictions = self._get_msmt_predictions(target_features)
        
        high_confidence_labels = self._confidence_based_filtering(source_predictions)
        
        self._update_pseudo_labels(target_paths, high_confidence_labels)
        
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pseudo_label_end_time = time.perf_counter()
        self.pseudo_label_generation_time = pseudo_label_end_time - pseudo_label_start_time
        
        return self.pseudo_labels, self.pseudo_confidences

    def _collect_target_features(self, net, target_loader):
        net.eval()
        target_features = []
        target_paths = []
        target_gts = []

        with torch.no_grad():
            for sample in iter(target_loader):
                data = sample['Img'].cuda()
                paths = sample['Path']

                if isinstance(paths, (list, tuple)):
                    target_paths.extend(paths)
                else:
                    target_paths.append(paths)

                if 'Label' in sample.keys():
                    target_gts.append(sample['Label'].cuda())

                output = net.forward(data)
                feature = output[self.feat_key].data
                target_features.append(feature)

        target_features = torch.cat(target_features, dim=0)
        target_gt = torch.cat(target_gts, dim=0) if len(target_gts) > 0 else None
        
        if len(target_paths) != target_features.shape[0]:
            raise ValueError(f"Path count ({len(target_paths)}) does not match feature count ({target_features.shape[0]})")

        return target_features, target_paths, target_gt

    def _get_msmt_predictions(self, target_features):
        source_predictions = {}
        
        for source_name, source_centers in self.source_centers.items():
            dists = self.Dist.get_dist(target_features, source_centers, cross=True)
            
            confidences = 1.0 - dists
            
            source_predictions[source_name] = {
                'confidences': confidences,
            }
        
        return source_predictions

    def _confidence_based_filtering(self, source_predictions):
        num_samples = len(self.samples['data'])
        num_sources = len(source_predictions)
        all_labels = {}
        
        for i in range(num_samples):
            class_conf_sum = torch.zeros(self.num_classes).cuda()
            
            for source_name in source_predictions:
                confs = source_predictions[source_name]['confidences'][i]
                class_conf_sum += confs
            
            avg_class_conf = class_conf_sum / num_sources
            
            max_conf, pseudo_label = torch.max(avg_class_conf, dim=0)
            
            source_confs_for_label = {}
            for source_name in source_predictions:
                confs = source_predictions[source_name]['confidences'][i]
                source_confs_for_label[source_name] = confs[pseudo_label].item()
            
            sample_path = self.samples['data'][i]
            all_labels[sample_path] = {
                'label': pseudo_label.item(),
                'confidence': max_conf.item(),
                'source_confs': source_confs_for_label,
            }
        
        filter1_labels = {}
        for path, label_info in all_labels.items():
            if label_info['confidence'] >= self.pseudo_threshold:
                filter1_labels[path] = label_info
        
        high_confidence_labels = {}
        for path, label_info in filter1_labels.items():
            all_sources_pass = all(conf >= self.confidence_margin for conf in label_info['source_confs'].values())
            if all_sources_pass:
                high_confidence_labels[path] = label_info
        
        self.all_pseudo_labels = all_labels
        self.filter1_labels = filter1_labels
        self.filter2_labels = high_confidence_labels
        
        return high_confidence_labels

    def _update_pseudo_labels(self, target_paths, high_confidence_labels):
        self.pseudo_labels = {}
        self.pseudo_confidences = {}
        
        for path in target_paths:
            if path in high_confidence_labels:
                label_info = high_confidence_labels[path]
                self.pseudo_labels[path] = label_info['label']
                self.pseudo_confidences[path] = label_info['confidence']
