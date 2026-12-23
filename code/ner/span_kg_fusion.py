"""Span-level KG evidence. A term added to the score of span (i, j), based on the KG node that matches the span
itself and modulated by a gate that depends on the context and the match type.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

GATE_MODES = ('none', 'ctx', 'ctx_novelty')
NUM_MATCH_TYPES = 4


class SpanKGFusion(nn.Module):
    def __init__(self, kg_matrix, num_classes, d_span=256, d_kg_proj=64,
                 d_match=8, n_semtypes=126, gate_mode='ctx_novelty',
                 freeze_kg=False):
        super().__init__()
        if gate_mode not in GATE_MODES:
            raise ValueError(f'gate_mode must be one of {GATE_MODES}, got {gate_mode!r}')
        self.gate_mode = gate_mode

        n_rows, kg_dim = kg_matrix.shape
        self.node_emb = nn.Embedding(n_rows + 1, kg_dim, padding_idx=0)
        with torch.no_grad():
            self.node_emb.weight[1:] = torch.from_numpy(kg_matrix)
        self.node_emb.weight.requires_grad = not freeze_kg

        self.kg_proj = nn.Linear(kg_dim, d_kg_proj)
        self.semtype_emb = nn.Embedding(n_semtypes + 1, d_kg_proj, padding_idx=0)
        self.match_emb = nn.Embedding(NUM_MATCH_TYPES, d_match)

        if gate_mode == 'none':
            self.gate_mlp = None
        else:
            gate_in = 2 * d_span + d_kg_proj + (d_match if gate_mode == 'ctx_novelty' else 0)
            self.gate_mlp = nn.Sequential(
                nn.Linear(gate_in, d_kg_proj), nn.ReLU(),
                nn.Linear(d_kg_proj, 1),
            )
        self.score_head = nn.Linear(2 * d_kg_proj, num_classes)

    def forward(self, start_feat, end_feat, span_kg_row, span_kg_match,
                span_kg_semtype):
        B, W, _ = start_feat.shape
        L = span_kg_row.size(2)

        e_kg = self.kg_proj(self.node_emb(span_kg_row))
        sem = self.semtype_emb(span_kg_semtype)
        sem_mask = (span_kg_semtype > 0).unsqueeze(-1).to(sem.dtype)
        e_sty = (sem * sem_mask).sum(3) / sem_mask.sum(3).clamp(min=1.0)

        if self.gate_mlp is None:
            gate = torch.ones(B, W, L, 1, device=e_kg.device, dtype=e_kg.dtype)
        else:
            s = start_feat.unsqueeze(2).expand(B, W, L, start_feat.size(-1))
            idx = (torch.arange(W, device=e_kg.device).view(1, W, 1)
                   + torch.arange(L, device=e_kg.device).view(1, 1, L)).clamp(max=W - 1)
            e = end_feat.gather(1, idx.reshape(1, -1, 1).expand(B, W * L, end_feat.size(-1)))
            e = e.view(B, W, L, end_feat.size(-1))
            parts = [s, e, e_kg]
            if self.gate_mode == 'ctx_novelty':
                parts.append(self.match_emb(span_kg_match))
            gate = torch.sigmoid(self.gate_mlp(torch.cat(parts, dim=-1)))

        delta = gate * self.score_head(torch.cat([e_kg, e_sty], dim=-1))

        active = (span_kg_match > 0).unsqueeze(-1).to(delta.dtype)
        return delta * active, gate


def scatter_span_delta(scores, delta):
    B, W, L, C = delta.shape
    dev = delta.device
    i_idx = torch.arange(W, device=dev).view(1, W, 1).expand(B, W, L)
    l_idx = torch.arange(L, device=dev).view(1, 1, L).expand(B, W, L)
    j_idx = i_idx + l_idx
    keep = (j_idx < W).unsqueeze(-1).to(delta.dtype)
    j_safe = j_idx.clamp(max=W - 1).unsqueeze(-1).expand(B, W, L, C)
    return scores.scatter_add(2, j_safe, delta * keep)


class KGDistillHead(nn.Module):

    def __init__(self, d_span=256, kg_dim=128, n_semtypes=126, temperature=0.07):
        super().__init__()
        self.proj = nn.Linear(2 * d_span, kg_dim)
        self.semtype_head = nn.Linear(2 * d_span, n_semtypes)
        self.temperature = temperature

    def loss(self, span_feat, node_vec, semtype_target):
        if span_feat.size(0) == 0:
            return span_feat.new_zeros(())

        z = F.normalize(self.proj(span_feat), dim=-1)
        t = F.normalize(node_vec.to(z.dtype), dim=-1)
        logits = z @ t.t() / self.temperature
        labels = torch.arange(z.size(0), device=z.device)
        nce = F.cross_entropy(logits, labels)

        bce = F.binary_cross_entropy_with_logits(
            self.semtype_head(span_feat), semtype_target.to(span_feat.dtype))
        return nce + bce
