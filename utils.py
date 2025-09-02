import torch
from torch.optim.optimizer import Optimizer
import random

class ConsensusOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, base_opt=torch.optim.SGD, consensus_threshold=0.7, domain_threshold=2, mode="parameter", debug=False):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)
        # Fix: Use self.param_groups for base optimizer
        self.base_opt = base_opt(self.param_groups)
        self.consensus_threshold = consensus_threshold
        self.domain_threshold = domain_threshold
        self.debug = debug
        assert mode in ["parameter", "block"], "mode must be 'parameter' or 'block'"
        self.mode = mode

    @torch.no_grad()
    def step(self, closure=None, per_domain_grads=None):
        # we need per-domain grads for consensus
        assert per_domain_grads is not None, "per_domain_grads (list of dicts) must be passed in"
        
        num_domains = len(per_domain_grads)
        assert self.domain_threshold <= num_domains, f"domain_threshold ({self.domain_threshold}) cannot be greater than number of domains ({num_domains})"

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grads = torch.stack([d[p] for d in per_domain_grads], dim=0)  # [num_domains, ...]

                if self.mode == "parameter":
                    # Element-wise sign checking
                    signs = torch.sign(grads)
                    
                    # Count how many domains agree with the first domain's sign for each element
                    agree_with_first = (signs == signs[0]).float().sum(dim=0)
                    
                    # Create agreement mask: True where at least domain_threshold domains agree
                    agree_mask = agree_with_first >= self.domain_threshold
                    
                    # Calculate mean gradient
                    mean_grad = grads.mean(0)
                    
                    # Apply agreement mask
                    consensus_grad = mean_grad * agree_mask.float()
                    
                    # Handle conflicts: randomly keep some conflicts based on consensus_threshold
                    conflict_mask = ~agree_mask
                    num_conflicts = conflict_mask.sum().item()
                    
                    if self.debug:
                        print(f"Parameter {p.shape}: {num_conflicts} conflicts out of {conflict_mask.numel()} elements ({100*num_conflicts/conflict_mask.numel():.1f}%)")
                    
                    if num_conflicts > 0:
                        # consensus_threshold represents fraction of conflicts to allow
                        max_conflicts_to_keep = int(num_conflicts * (1-self.consensus_threshold))
                        conflicts_to_keep = min(num_conflicts, max_conflicts_to_keep)
                        
                        if self.debug:
                            print(f"  Keeping {conflicts_to_keep} conflicts (threshold {self.consensus_threshold})")
                        
                        if conflicts_to_keep > 0:
                            # Get indices of conflicts
                            conflict_indices = torch.where(conflict_mask.flatten())[0]
                            
                            # Randomly select conflicts to keep
                            if conflicts_to_keep < num_conflicts:
                                # Use deterministic random selection for reproducibility
                                torch.manual_seed(hash(p.data_ptr()) % 2**32)  # Use parameter address as seed
                                selected_conflicts = torch.randperm(num_conflicts)[:conflicts_to_keep]
                                conflicts_to_keep_indices = conflict_indices[selected_conflicts]
                            else:
                                conflicts_to_keep_indices = conflict_indices
                            
                            # Create mask for conflicts to keep
                            keep_conflict_mask = torch.zeros_like(conflict_mask.flatten())
                            keep_conflict_mask[conflicts_to_keep_indices] = 1
                            keep_conflict_mask = keep_conflict_mask.view_as(conflict_mask)
                            
                            # Add back the selected conflicts
                            consensus_grad = consensus_grad + mean_grad * keep_conflict_mask.float()
                    
                    p.grad = consensus_grad

                elif self.mode == "block":
                    # split along output dimension (neurons or filters)
                    if len(grads.shape) < 2:
                        # Handle 1D tensors (bias terms) by treating as parameter mode
                        signs = torch.sign(grads)
                        agree_with_first = (signs == signs[0]).float().sum(dim=0)
                        agree_mask = agree_with_first >= self.domain_threshold
                        mean_grad = grads.mean(0)
                        consensus_grad = mean_grad * agree_mask.float()
                        
                        # Handle conflicts for 1D tensors
                        conflict_mask = ~agree_mask
                        num_conflicts = conflict_mask.sum().item()
                        
                        if num_conflicts > 0:
                            max_conflicts_to_keep = int(num_conflicts * self.consensus_threshold)
                            conflicts_to_keep = min(num_conflicts, max_conflicts_to_keep)
                            
                            if conflicts_to_keep > 0:
                                conflict_indices = torch.where(conflict_mask)[0]
                                
                                if conflicts_to_keep < num_conflicts:
                                    torch.manual_seed(hash(p.data_ptr()) % 2**32)
                                    selected_conflicts = torch.randperm(num_conflicts)[:conflicts_to_keep]
                                    conflicts_to_keep_indices = conflict_indices[selected_conflicts]
                                else:
                                    conflicts_to_keep_indices = conflict_indices
                                
                                keep_conflict_mask = torch.zeros_like(conflict_mask)
                                keep_conflict_mask[conflicts_to_keep_indices] = 1
                                consensus_grad = consensus_grad + mean_grad * keep_conflict_mask.float()
                        
                        p.grad = consensus_grad
                    else:
                        out_dim = grads.shape[1]
                        consensus_grad = torch.zeros_like(grads[0])
                        total_blocks = 0
                        kept_blocks = 0
                        
                        for unit in range(out_dim):
                            unit_grads = grads[:, unit].reshape(len(grads), -1)
                            sims = []
                            for i in range(len(unit_grads)):
                                for j in range(i+1, len(unit_grads)):
                                    sims.append(torch.nn.functional.cosine_similarity(
                                        unit_grads[i], unit_grads[j], dim=0))
                            mean_sim = torch.mean(torch.stack(sims))
                            total_blocks += 1
                            
                            if mean_sim >= self.consensus_threshold:
                                consensus_grad[unit] = unit_grads.mean(0).view_as(consensus_grad[unit])
                                kept_blocks += 1
                            else:
                                consensus_grad[unit] = torch.zeros_like(consensus_grad[unit])
                        
                        if self.debug:
                            print(f"Block {p.shape}: {kept_blocks}/{total_blocks} blocks kept (threshold {self.consensus_threshold})")
                        
                        p.grad = consensus_grad

        self.base_opt.step(closure)

def compute_consensus_gradients(per_domain_grads, consensus_threshold=0.7, domain_threshold=2, mode="parameter"):
    """Compute consensus gradients from per-domain gradients"""
    consensus_grads = {}
    
    # Get the first parameter to determine structure
    first_param = None
    for grad_dict in per_domain_grads:
        for param in grad_dict.keys():
            first_param = param
            break
        if first_param is not None:
            break
    
    if first_param is None:
        return consensus_grads
    
    num_domains = len(per_domain_grads)
    assert domain_threshold <= num_domains, f"domain_threshold ({domain_threshold}) cannot be greater than number of domains ({num_domains})"
    
    # Stack all gradients for each parameter
    for param in per_domain_grads[0].keys():
        grads = torch.stack([d[param] for d in per_domain_grads], dim=0)  # [num_domains, ...]
        
        if mode == "parameter":
            # Element-wise sign checking
            signs = torch.sign(grads)
            
            # Count how many domains agree with the first domain's sign for each element
            agree_with_first = (signs == signs[0]).float().sum(dim=0)
            
            # Create agreement mask: True where at least domain_threshold domains agree
            agree_mask = agree_with_first >= domain_threshold
            
            # Calculate mean gradient
            mean_grad = grads.mean(0)
            
            # Apply agreement mask
            consensus_grad = mean_grad * agree_mask.float()
            
            # Handle conflicts: randomly keep some conflicts based on consensus_threshold
            conflict_mask = ~agree_mask
            num_conflicts = conflict_mask.sum().item()
            
            if num_conflicts > 0:
                # consensus_threshold represents fraction of conflicts to allow
                max_conflicts_to_keep = int(num_conflicts * (1-consensus_threshold))
                conflicts_to_keep = min(num_conflicts, max_conflicts_to_keep)
                
                if conflicts_to_keep > 0:
                    # Get indices of conflicts
                    conflict_indices = torch.where(conflict_mask.flatten())[0]
                    
                    # Randomly select conflicts to keep
                    if conflicts_to_keep < num_conflicts:
                        # Use deterministic random selection for reproducibility
                        torch.manual_seed(hash(param.data_ptr()) % 2**32)  # Use parameter address as seed
                        selected_conflicts = torch.randperm(num_conflicts)[:conflicts_to_keep]
                        conflicts_to_keep_indices = conflict_indices[selected_conflicts]
                    else:
                        conflicts_to_keep_indices = conflict_indices
                    
                    # Create mask for conflicts to keep
                    keep_conflict_mask = torch.zeros_like(conflict_mask.flatten())
                    keep_conflict_mask[conflicts_to_keep_indices] = 1
                    keep_conflict_mask = keep_conflict_mask.view_as(conflict_mask)
                    
                    # Add back the selected conflicts
                    consensus_grad = consensus_grad + mean_grad * keep_conflict_mask.float()
            
            consensus_grads[param] = consensus_grad

        elif mode == "block":
            # split along output dimension (neurons or filters)
            if len(grads.shape) < 2:
                # Handle 1D tensors (bias terms) using cosine similarity like block mode
                sims = []
                for i in range(len(grads)):
                    for j in range(i+1, len(grads)):
                        sims.append(torch.nn.functional.cosine_similarity(
                            grads[i].flatten(), grads[j].flatten(), dim=0))
                mean_sim = torch.mean(torch.stack(sims))
                consensus_grads[param] = grads.mean(0) if mean_sim >= consensus_threshold else torch.zeros_like(grads[0])
            else:
                out_dim = grads.shape[1]
                consensus_grad = torch.zeros_like(grads[0])
                for unit in range(out_dim):
                    unit_grads = grads[:, unit].reshape(len(grads), -1)
                    sims = []
                    for i in range(len(unit_grads)):
                        for j in range(i+1, len(unit_grads)):
                            sims.append(torch.nn.functional.cosine_similarity(
                                unit_grads[i], unit_grads[j], dim=0))
                    mean_sim = torch.mean(torch.stack(sims))
                    consensus_grad[unit] = unit_grads.mean(0).view_as(consensus_grad[unit]) \
                        if mean_sim >= consensus_threshold else torch.zeros_like(consensus_grad[unit])
                consensus_grads[param] = consensus_grad
    
    return consensus_grads
