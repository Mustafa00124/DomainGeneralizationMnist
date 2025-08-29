import torch
from torch.optim.optimizer import Optimizer

class ConsensusOptimizer(Optimizer):
    def __init__(self, params, lr=1e-3, base_opt=torch.optim.SGD, consensus_threshold=0.7, mode="parameter"):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)
        # Fix: Use self.param_groups for base optimizer
        self.base_opt = base_opt(self.param_groups)
        self.consensus_threshold = consensus_threshold
        assert mode in ["parameter", "block"], "mode must be 'parameter' or 'block'"
        self.mode = mode

    @torch.no_grad()
    def step(self, closure=None, per_domain_grads=None):
        # we need per-domain grads for consensus
        assert per_domain_grads is not None, "per_domain_grads (list of dicts) must be passed in"

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue

                grads = torch.stack([d[p] for d in per_domain_grads], dim=0)  # [num_domains, ...]

                if self.mode == "parameter":
                    # treat the entire tensor as a vector
                    sims = []
                    for i in range(len(grads)):
                        for j in range(i+1, len(grads)):
                            sims.append(torch.nn.functional.cosine_similarity(
                                grads[i].flatten(), grads[j].flatten(), dim=0))
                    mean_sim = torch.mean(torch.stack(sims))
                    p.grad = grads.mean(0) if mean_sim >= self.consensus_threshold else torch.zeros_like(p)

                elif self.mode == "block":
                    # split along output dimension (neurons or filters)
                    if len(grads.shape) < 2:
                        # Handle 1D tensors (bias terms) by treating as parameter mode
                        sims = []
                        for i in range(len(grads)):
                            for j in range(i+1, len(grads)):
                                sims.append(torch.nn.functional.cosine_similarity(
                                    grads[i].flatten(), grads[j].flatten(), dim=0))
                        mean_sim = torch.mean(torch.stack(sims))
                        p.grad = grads.mean(0) if mean_sim >= self.consensus_threshold else torch.zeros_like(p)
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
                                if mean_sim >= self.consensus_threshold else torch.zeros_like(consensus_grad[unit])
                        p.grad = consensus_grad

        self.base_opt.step(closure)
