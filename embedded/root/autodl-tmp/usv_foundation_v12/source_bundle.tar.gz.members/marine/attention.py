"""HeteroMRTA's agent/task attention policy for APF marine observation assignments.

Adapted from marmotlab/HeteroMRTA, attention.py, distributed under Apache-2.0.
Feature dimensions are supplied by the marine scheduler. Upstream parameter names,
dimensions and layer order are retained, including the decoder's dormant self-
attention weights, so equally sized network state dicts remain interchangeable.
"""

import math

import torch
from torch import nn


def padding_mask(query_rows, key_rows):
    """True excludes padding. Each physical row has an explicit nonzero marker."""
    return query_rows.eq(0).all(-1).unsqueeze(-1) | key_rows.eq(0).all(-1).unsqueeze(1)


class SingleHeadAttention(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.w_query = nn.Parameter(torch.empty(embedding_dim, embedding_dim))
        self.w_key = nn.Parameter(torch.empty(embedding_dim, embedding_dim))
        self.norm_factor = 1.0 / math.sqrt(embedding_dim)
        self.tanh_clipping = 10
        for param in self.parameters():
            nn.init.uniform_(param, -self.norm_factor, self.norm_factor)

    def forward(self, query, memory, mask):
        q = query @ self.w_query
        k = memory @ self.w_key
        logits = self.tanh_clipping * torch.tanh((q @ k.transpose(-2, -1)) * self.norm_factor)
        log_prob = torch.log_softmax(logits.masked_fill(mask, -torch.inf), dim=-1)
        return log_prob.exp(), log_prob


class MultiHeadAttention(nn.Module):
    def __init__(self, embedding_dim, n_heads):
        super().__init__()
        if embedding_dim % n_heads:
            raise ValueError("embedding_dim must be divisible by the number of heads")
        self.n_heads = n_heads
        self.width = embedding_dim // n_heads
        for name in ("w_query", "w_key", "w_value"):
            setattr(self, name, nn.Parameter(torch.empty(n_heads, embedding_dim, self.width)))
        self.w_out = nn.Parameter(torch.empty(n_heads, self.width, embedding_dim))
        for param in self.parameters():
            radius = 1.0 / math.sqrt(param.size(-1))
            nn.init.uniform_(param, -radius, radius)

    def project(self, x, weights):
        batch, length, width = x.shape
        flat = x.reshape(-1, width)
        return (flat @ weights).reshape(self.n_heads, batch, length, self.width)

    def forward(self, query, memory=None, mask=None):
        if memory is None:
            memory = query
        q = self.project(query, self.w_query)
        k = self.project(memory, self.w_key)
        v = self.project(memory, self.w_value)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.width)
        # A fully padded query must have a finite backward pass and zero message.
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(0), torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        if mask is not None:
            weights = weights.masked_fill(mask.unsqueeze(0), 0)
        heads = (weights @ v).permute(1, 2, 0, 3).flatten(2)
        return heads @ self.w_out.flatten(0, 1)


class Normalization(nn.Module):
    def __init__(self, embedding_dim):
        super().__init__()
        self.normalizer = nn.LayerNorm(embedding_dim)

    def forward(self, x):
        return self.normalizer(x)


class GateFFNDense(nn.Module):
    def __init__(self, width, hidden=512):
        super().__init__()
        self.W = nn.Linear(width, hidden, bias=False)
        self.V = nn.Linear(width, hidden, bias=False)
        self.W2 = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.W2(torch.sigmoid(self.W(x)) * self.V(x))


class GateFFNLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.DenseReluDense = GateFFNDense(width)
        self.layer_norm = Normalization(width)

    def forward(self, x):
        return self.DenseReluDense(self.layer_norm(x))


class EncoderLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.multiHeadAttention = MultiHeadAttention(width, heads)
        self.normalization1 = Normalization(width)
        self.feedForward = GateFFNLayer(width)

    def forward(self, x, mask):
        x = x + self.multiHeadAttention(self.normalization1(x), mask=mask)
        return x + self.feedForward(x)


class DecoderLayer(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.dec_self_attn = MultiHeadAttention(width, heads)
        self.multiHeadAttention = MultiHeadAttention(width, heads)
        self.feedForward = GateFFNLayer(width)
        self.normalization1 = Normalization(width)
        self.normalization2 = Normalization(width)

    def forward(self, x, memory, mask):
        x = x + self.multiHeadAttention(self.normalization1(x), self.normalization2(memory), mask)
        return x + self.feedForward(x)


class Encoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(width, 8)])

    def forward(self, x, mask):
        for layer in self.layers:
            x = layer(x, mask)
        return x


class Decoder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(width, 8) for _ in range(2)])

    def forward(self, x, memory, mask):
        for layer in self.layers:
            x = layer(x, memory, mask)
        return x


def mean_valid_embeddings(rows, embeddings):
    valid = rows.ne(0).any(-1).unsqueeze(-1)
    return (embeddings * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)


class AttentionNet(nn.Module):
    """One self-encoder per node type, two independent cross stacks, global decoder and pointer."""

    def __init__(self, agent_input_dim, task_input_dim, embedding_dim=128):
        super().__init__()
        self.agent_embedding = nn.Linear(agent_input_dim, embedding_dim)
        self.task_embedding = nn.Linear(task_input_dim, embedding_dim)
        self.fusion = nn.Linear(3 * embedding_dim, embedding_dim)
        self.taskEncoder = Encoder(embedding_dim)
        self.crossDecoder1 = Decoder(embedding_dim)
        self.crossDecoder2 = Decoder(embedding_dim)
        self.agentEncoder = Encoder(embedding_dim)
        self.globalDecoder = Decoder(embedding_dim)
        self.pointer = SingleHeadAttention(embedding_dim)

    def forward(self, tasks, agents, global_mask, index):
        mask = global_mask.reshape(tasks.shape[0], 1, tasks.shape[1]).bool()
        task_embeddings = self.task_embedding(tasks)
        agent_embeddings = self.agent_embedding(agents)
        task_features = self.taskEncoder(task_embeddings, padding_mask(tasks, tasks))
        agent_features = self.agentEncoder(agent_embeddings, padding_mask(agents, agents))
        tasks_with_agents = self.crossDecoder1(task_features, agent_features, padding_mask(tasks, agents))
        agents_with_tasks = self.crossDecoder2(agent_features, task_features, padding_mask(agents, tasks))
        query = agents_with_tasks.gather(1, index.reshape(-1, 1, 1).expand(-1, 1, agents_with_tasks.size(-1)))
        query = self.fusion(torch.cat([
            query, mean_valid_embeddings(tasks, task_embeddings), mean_valid_embeddings(agents, agent_embeddings)
        ], dim=-1))
        query = self.globalDecoder(query, tasks_with_agents, mask)
        probs, logps = self.pointer(query, tasks_with_agents, mask)
        return probs.squeeze(1), logps.squeeze(1)
