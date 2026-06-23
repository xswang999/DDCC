import torch
import torch.nn.functional as F


class DynamicWeightScheduler:
    
    def __init__(self, 
                 total_weight=0.5,
                 schedule_type='dynamic_weights',
                 max_iterations=20000,
                 intra_temperature=2.0,
                 inter_temperature=2.0):
        self.total_weight = total_weight
        self.schedule_type = schedule_type
        self.max_iterations = max_iterations
        self.intra_temperature = intra_temperature
        self.inter_temperature = inter_temperature
        
        valid_schemes = ['fixed', 'dynamic_weights']
        if schedule_type not in valid_schemes:
            raise ValueError(f"Invalid schedule scheme: {schedule_type}, must be one of {valid_schemes}")
    
    def get_weights(self, current_iter, d_ccc_loss_value=None, d_dcc_loss_value=None,
                   intra_class=None, inter_class=None, intra_domain=None, inter_domain=None):
        if self.schedule_type == 'fixed':
            return self._fixed_weight()
        elif self.schedule_type == 'dynamic_weights':
            return self._dynamic_weights_component_based(intra_class, inter_class, intra_domain, inter_domain)
        else:
            raise ValueError(f"Unknown schedule scheme: {self.schedule_type}")
    
    def _fixed_weight(self):
        return {
            'd_ccc_weight': 0.5,
            'd_dcc_weight': 0.5,
            'total_weight': self.total_weight
        }

    def _dynamic_weights_component_based(self, intra_class, inter_class, intra_domain, inter_domain):
        if intra_class is None or inter_class is None or intra_domain is None or inter_domain is None:
            raise ValueError("dynamic_weights requires intra_class, inter_class, intra_domain, inter_domain parameters")
        
        intra_class_tensor = intra_class if torch.is_tensor(intra_class) else torch.tensor(intra_class)
        inter_class_tensor = inter_class if torch.is_tensor(inter_class) else torch.tensor(inter_class)
        intra_domain_tensor = intra_domain if torch.is_tensor(intra_domain) else torch.tensor(intra_domain)
        inter_domain_tensor = inter_domain if torch.is_tensor(inter_domain) else torch.tensor(inter_domain)
        
        intra_class_val = intra_class.item() if hasattr(intra_class, 'item') else intra_class
        inter_class_val = inter_class.item() if hasattr(inter_class, 'item') else inter_class
        intra_domain_val = intra_domain.item() if hasattr(intra_domain, 'item') else intra_domain
        inter_domain_val = inter_domain.item() if hasattr(inter_domain, 'item') else inter_domain
        
        intra_values = torch.tensor([intra_class_val, intra_domain_val], dtype=torch.float32)
        intra_weights = F.softmax(intra_values / self.intra_temperature, dim=0)
        intra_weight_d_ccc = intra_weights[0].item()
        intra_weight_d_dcc = intra_weights[1].item()
        
        inter_values = torch.tensor([-inter_class_val, -inter_domain_val], dtype=torch.float32)
        inter_weights = F.softmax(inter_values / self.inter_temperature, dim=0)
        inter_weight_d_ccc = inter_weights[0].item()
        inter_weight_d_dcc = inter_weights[1].item()
        
        weighted_intra = intra_weight_d_ccc * intra_class_tensor + intra_weight_d_dcc * intra_domain_tensor
        weighted_inter = inter_weight_d_ccc * inter_class_tensor + inter_weight_d_dcc * inter_domain_tensor
        dynamic_weights_loss = weighted_intra - weighted_inter
        
        return {
            'dynamic_weights_loss': dynamic_weights_loss,
            'total_weight': self.total_weight,
            'intra_weight_d_ccc': intra_weight_d_ccc,
            'intra_weight_d_dcc': intra_weight_d_dcc,
            'inter_weight_d_ccc': inter_weight_d_ccc,
            'inter_weight_d_dcc': inter_weight_d_dcc
        }

    def print_weight_info(self, current_iter, weights, d_ccc_loss_value=None, d_dcc_loss_value=None):
        pass
