import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Callable

class _Expert(nn.Module):
    """An expert module that uses a functional activation."""
    def __init__(self, embed_dim: int, ffn_dim: int, activation: Callable):
        super().__init__()
        self.w1 = nn.Linear(embed_dim, ffn_dim)
        self.w2 = nn.Linear(ffn_dim, embed_dim)
        self.activation = activation

    def forward(self, x):
        return self.w2(self.activation(self.w1(x)))

class MoEFFN(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        ffn_dim: int,
        num_experts: int,
        top_k: int = 1,
        activation: Callable = F.relu,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.ffn_dim = ffn_dim
        self.num_experts = num_experts
        self.top_k = top_k

        # Gating network
        self.gate = nn.Linear(embed_dim, num_experts, bias=False)

        # Expert networks
        self.experts = nn.ModuleList(
            [_Expert(embed_dim, ffn_dim, activation) for _ in range(num_experts)]
        )
        
        # for load balancing loss
        self.softplus = nn.Softplus()
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: input tensor with shape [seq_len, batch_size, embed_dim]
        Returns:
            y: output tensor with shape [seq_len, batch_size, embed_dim]
            aux_loss: load balancing loss
            gating_logits: raw gating scores
        """
        original_shape = x.shape
        assert len(original_shape) == 3, "Input tensor must be 3D"
        
        # Reshape to 2D for MoE processing
        x = x.reshape(-1, self.embed_dim)

        # x shape: [N, C] where N is num_tokens, C is embed_dim
        N, C = x.shape

        # Gating scores
        gating_logits = self.gate(x) # [N, E]
        
        # Softmax over experts
        gating_probs = self.softmax(gating_logits) # [N, E]

        # Calculate load balancing loss
        # Formula from V-MoE paper: alpha * sum(mean(gate_probs_i) * mean(tokens_per_expert_i))
        # Simplified: L_aux = mean(P_i) * mean(f_i) where P is fraction of tokens and f is router prob
        tokens_per_expert = torch.mean(gating_probs, dim=0) # [E]
        router_probs_per_expert = torch.mean(gating_probs.float(), dim=0) # [E]
        aux_loss = torch.sum(tokens_per_expert * router_probs_per_expert) * self.num_experts

        # Get top-k experts
        top_k_probs, top_k_indices = torch.topk(gating_probs, self.top_k, dim=1) # [N, k], [N, k]

        # Normalize top-k probabilities
        top_k_probs = top_k_probs / torch.sum(top_k_probs, dim=1, keepdim=True) # [N, k]

        # Create a sparse dispatch tensor
        y = torch.zeros_like(x) # [N, C]
        
        # This part is a bit tricky for autograd. We iterate over experts.
        # This is less efficient than a fully vectorized version but easier to understand.
        for i in range(self.num_experts):
            # Find tokens that have this expert in their top-k list
            token_indices, expert_rank = torch.where(top_k_indices == i)

            if token_indices.numel() > 0:
                # Get the corresponding inputs and router probabilities
                x_in = x[token_indices]
                probs_in = top_k_probs[token_indices, expert_rank].unsqueeze(1)

                # Get expert output and scale it by its probability
                expert_out = self.experts[i](x_in)
                y.index_add_(0, token_indices, expert_out * probs_in)

        y = y.reshape(original_shape)

        return y, aux_loss, gating_logits 