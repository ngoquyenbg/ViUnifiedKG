"""Span-enumeration NER model. Every span [i, j] (up to max_span_len words) is scored with a biaffine layer on
PhoBERT word representations, optionally concatenated with word-level KG features.

The Biaffine layer follows the implementation of LindgeW/BiaffineNER (Apache-2.0).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

import config as C


class Biaffine(nn.Module):
    def __init__(self, in_features, out_features=1, bias=(True, True)):
        super().__init__()
        self.in_features  = in_features
        self.out_features = out_features
        self.bias = bias
        self.linear_input_size  = in_features + bias[0]
        self.linear_output_size = out_features * (in_features + bias[1])
        self.linear = nn.Linear(self.linear_input_size, self.linear_output_size, bias=False)
        nn.init.xavier_uniform_(self.linear.weight)

    def forward(self, input1, input2):
        batch_size, len1, dim1 = input1.size()
        _, len2, dim2 = input2.size()

        if self.bias[0]:
            ones = input1.new_ones(batch_size, len1, 1)
            input1 = torch.cat((input1, ones), dim=-1)
        if self.bias[1]:
            ones = input2.new_ones(batch_size, len2, 1)
            input2 = torch.cat((input2, ones), dim=-1)

        affine = self.linear(input1)
        affine = affine.reshape(batch_size, len1 * self.out_features, dim2 + self.bias[1])
        biaffine = torch.bmm(affine, input2.transpose(1, 2))
        biaffine = biaffine.reshape(batch_size, len1, self.out_features, len2)
        biaffine = biaffine.transpose(2, 3)
        return biaffine


class SpanNER(nn.Module):
    def __init__(self, bert_model=C.BERT_MODEL,
                 entity_types=None,
                 num_semtypes=0, num_cuis=0,
                 d_semtype=16, d_cui=32,
                 use_graph=False, d_graph=8,
                 kg_dim=0, d_kg=32, kg_matrix=None, freeze_kg_emb=False,
                 kg_match_pos=False, d_bert=0, kg_type_aux=0, n_kg_types=0,
                 use_trigger=False, d_trigger=8,
                 use_pos=False, d_pos=16, pos_boundary=False,
                 use_gaz_span=False, use_gaz_gate=False,
                 max_span_len=12, d_span=256,
                 span_kg_matrix=None, span_kg_gate='ctx_novelty',
                 n_semtypes_kg=126, freeze_span_kg=False, distill_weight=0.0,
                 span_kg_delta=True,
                 dropout=0.33, o_weight=0.1, no_bert=False,
                 blend_self_kg=False):
        super().__init__()
        self.entity_types = entity_types or []
        self.num_classes  = 1 + len(self.entity_types)
        self.type2idx = {t: i + 1 for i, t in enumerate(self.entity_types)}
        self.idx2type = {i + 1: t for i, t in enumerate(self.entity_types)}
        self.max_span_len = max_span_len

        self.bert = AutoModel.from_pretrained(bert_model) if not no_bert else None
        H = self.bert.config.hidden_size if self.bert is not None else 0
        self.bert_proj = nn.Linear(H, d_bert) if (d_bert and self.bert is not None) else None
        if self.bert_proj is not None:
            H = d_bert

        self.semtype_emb = nn.Embedding(num_semtypes, d_semtype) if num_semtypes > 0 else None
        self.cui_emb      = nn.Embedding(num_cuis + 1, d_cui)    if num_cuis     > 0 else None
        self.graph_emb    = nn.Embedding(4, d_graph) if use_graph else None
        self.trigger_emb = (nn.Embedding(self.num_classes, d_trigger)
                            if use_trigger else None)

        self.pos_emb = nn.Embedding(C.NUM_POS, d_pos) if use_pos else None
        self.pos_ctx_emb = (nn.Embedding(C.NUM_POS, d_pos) if pos_boundary else None)

        if kg_dim > 0:
            n_kg_terms = kg_matrix.shape[0] if kg_matrix is not None else 1
            self.kg_emb_table = nn.Embedding(n_kg_terms + 1, kg_dim, padding_idx=0)
            if kg_matrix is not None:
                with torch.no_grad():
                    self.kg_emb_table.weight[1:] = torch.from_numpy(kg_matrix)
            if freeze_kg_emb:
                self.kg_emb_table.weight.requires_grad = False
            self.kg_proj = nn.Linear(kg_dim, d_kg, bias=False)
            self.self_kg_proj = nn.Linear(H, d_kg, bias=False)
            self.kg_pos_emb = (nn.Embedding(5, d_kg, padding_idx=0)
                               if kg_match_pos else None)
        else:
            self.kg_emb_table = None
            self.kg_proj = None
            self.kg_pos_emb = None
            self.self_kg_proj = None
        self.kg_aux_head = (nn.Linear(d_kg, self.num_classes)
                            if kg_dim > 0 else None)
        self.kg_type_aux = kg_type_aux
        self.blend_self_kg = blend_self_kg
        self.kg_type_head = (Biaffine(d_span, n_kg_types + 1)
                             if kg_type_aux > 0 and n_kg_types > 0 else None)

        self.gaz_bias = (nn.Embedding(4, self.num_classes)
                         if use_gaz_span else None)
        if self.gaz_bias is not None:
            nn.init.zeros_(self.gaz_bias.weight)

        feat_dim = (H
                    + (d_semtype if num_semtypes > 0 else 0)
                    + (d_cui     if num_cuis     > 0 else 0)
                    + (d_graph   if use_graph         else 0)
                    + (d_kg      if kg_dim > 0        else 0)
                    + (d_trigger if use_trigger       else 0)
                    + (d_pos     if use_pos           else 0)
                    + (2 * d_pos if pos_boundary      else 0))

        self.mlp_start = nn.Sequential(nn.Linear(feat_dim, d_span), nn.ELU())
        self.mlp_end   = nn.Sequential(nn.Linear(feat_dim, d_span), nn.ELU())
        self.ffnn_drop = dropout
        self.biaffine  = Biaffine(d_span, self.num_classes, bias=(True, True))
        self.gaz_gate = (Biaffine(d_span, 1, bias=(True, True))
                         if (use_gaz_span and use_gaz_gate) else None)
        self.span_kg = None
        if span_kg_matrix is not None:
            from span_kg_fusion import SpanKGFusion
            self.span_kg = SpanKGFusion(
                kg_matrix=span_kg_matrix, num_classes=self.num_classes,
                d_span=d_span, n_semtypes=n_semtypes_kg,
                gate_mode=span_kg_gate, freeze_kg=freeze_span_kg,
            )
        self.last_gate_stats = {}

        self.distill_weight = distill_weight
        self.span_kg_delta = span_kg_delta
        self.distill_head = None
        if span_kg_matrix is not None and distill_weight > 0:
            from span_kg_fusion import KGDistillHead
            self.distill_head = KGDistillHead(
                d_span=d_span, kg_dim=span_kg_matrix.shape[1],
                n_semtypes=n_semtypes_kg)
        self.drop = nn.Dropout(dropout)

        weights = torch.ones(self.num_classes)
        weights[0] = o_weight
        self.register_buffer('class_weights', weights)

    def _word_repr(self, batch):
        if self.bert is not None:
            h = self.bert(
                batch['input_ids'], batch['attention_mask'],
                batch.get('token_type_ids'),
            ).last_hidden_state
            if self.bert_proj is not None:
                h = self.bert_proj(h)
            parts = [h]
        else:
            parts = []

        if self.semtype_emb is not None:
            parts.append(self.semtype_emb(batch['umls_ids']))
        if self.cui_emb is not None:
            parts.append(self.cui_emb(batch['cui_ids']))
        if self.graph_emb is not None:
            parts.append(self.graph_emb(batch['graph_type_ids']))
        kg_feat_bpe = None
        if self.kg_emb_table is not None:
            kg_feat_bpe = self.kg_proj(self.kg_emb_table(batch['kg_term_id']))
            if 'kg_score' in batch:
                score = batch['kg_score'].unsqueeze(-1).to(kg_feat_bpe.dtype)
                if self.self_kg_proj is not None and self.blend_self_kg:
                    self_feat = self.self_kg_proj(h)
                    kg_feat_bpe = kg_feat_bpe * score + self_feat * (1.0 - score)
                else:
                    kg_feat_bpe = kg_feat_bpe * score
            if self.kg_pos_emb is not None and 'kg_pos_id' in batch:
                kg_feat_bpe = kg_feat_bpe + self.kg_pos_emb(batch['kg_pos_id'])
            parts.append(kg_feat_bpe)
        if self.trigger_emb is not None:
            parts.append(self.trigger_emb(batch['trigger_ids']))
        if self.pos_emb is not None:
            parts.append(self.pos_emb(batch['pos_ids']))
        h = torch.cat(parts, dim=-1) if len(parts) > 1 else parts[0]
        h = self.drop(h)

        B, L, D = h.shape
        word_start = batch['word_start']

        word_idx = (torch.cumsum(word_start.long(), dim=1) - 1).clamp(0, C.MAX_WORDS - 1)
        h_masked = h * word_start.unsqueeze(-1).to(h.dtype)
        word_repr = torch.zeros(B, C.MAX_WORDS, D, device=h.device, dtype=h.dtype)
        word_repr.scatter_add_(1, word_idx.unsqueeze(-1).expand(-1, -1, D), h_masked)
        word_lengths = word_start.sum(dim=1).clamp(max=C.MAX_WORDS)

        kg_word_feat = None
        if kg_feat_bpe is not None:
            Dk = kg_feat_bpe.size(-1)
            kg_masked = kg_feat_bpe * word_start.unsqueeze(-1).to(kg_feat_bpe.dtype)
            kg_word_feat = torch.zeros(B, C.MAX_WORDS, Dk, device=h.device, dtype=h.dtype)
            kg_word_feat.scatter_add_(1, word_idx.unsqueeze(-1).expand(-1, -1, Dk), kg_masked)

        if self.pos_ctx_emb is not None:
            pos_w = torch.zeros(B, C.MAX_WORDS, dtype=torch.long, device=h.device)
            pos_w.scatter_add_(1, word_idx, batch['pos_ids'] * word_start.long())
            prev_pos = torch.roll(pos_w, shifts=1, dims=1);  prev_pos[:, 0] = 0
            next_pos = torch.roll(pos_w, shifts=-1, dims=1); next_pos[:, -1] = 0
            word_repr = torch.cat(
                [word_repr, self.pos_ctx_emb(prev_pos), self.pos_ctx_emb(next_pos)],
                dim=-1)

        return word_repr, word_lengths, kg_word_feat

    def _score_grid(self, word_repr, W, batch=None):
        feat = word_repr[:, :W]
        start_feat = self.mlp_start(feat)
        end_feat   = self.mlp_end(feat)
        if self.training:
            start_feat = F.dropout(start_feat, self.ffnn_drop, training=True)
            end_feat   = F.dropout(end_feat,   self.ffnn_drop, training=True)
        scores = self.biaffine(start_feat, end_feat)
        self._last_kg_type_logits = (self.kg_type_head(start_feat, end_feat)
                                     if self.kg_type_head is not None else None)
        gate = None
        if self.gaz_gate is not None:
            gate = torch.sigmoid(self.gaz_gate(start_feat, end_feat))

        if self.span_kg is not None and batch is not None and 'span_kg_row' in batch:
            from span_kg_fusion import scatter_span_delta
            L = self.max_span_len
            delta, sk_gate = self.span_kg(
                start_feat, end_feat,
                batch['span_kg_row'][:, :W, :L],
                batch['span_kg_match'][:, :W, :L],
                batch['span_kg_semtype'][:, :W, :L],
            )
            if self.span_kg_delta:
                scores = scatter_span_delta(scores, delta)
            with torch.no_grad():
                mt = batch['span_kg_match'][:, :W, :L]
                self.last_gate_stats = {
                    int(c): float(sk_gate[mt == c].mean())
                    for c in (1, 2, 3) if bool((mt == c).any())
                }

        return scores, gate

    def _valid_mask(self, W, word_lengths, device):
        ar = torch.arange(W, device=device)
        i_idx = ar.view(1, W, 1).expand(word_lengths.size(0), W, W)
        j_idx = ar.view(1, 1, W).expand(word_lengths.size(0), W, W)
        wlen  = word_lengths.view(-1, 1, 1)
        valid = (j_idx >= i_idx) & (i_idx < wlen) & (j_idx < wlen) \
                & (j_idx - i_idx < self.max_span_len)
        return valid

    def _add_gaz_bias(self, scores, gate, gaz_spans_batch, W, device):
        if self.gaz_bias is None or gaz_spans_batch is None:
            return scores
        B = scores.size(0)
        grid = torch.zeros(B, W, W, dtype=torch.long, device=device)
        for b in range(B):
            for (i, j, gt) in gaz_spans_batch[b]:
                if i < W and j < W:
                    grid[b, i, j] = gt
        bias = self.gaz_bias(grid)
        if gate is not None:
            bias = bias * gate
        return scores + bias

    def forward(self, batch, gold_spans_batch, kg_aux_weight=0.0, gaz_spans_batch=None):
        word_repr, word_lengths, kg_word_feat = self._word_repr(batch)
        device = word_repr.device
        B = word_repr.size(0)
        W = max(int(word_lengths.max().item()), 1)

        scores, gate = self._score_grid(word_repr, W, batch=batch)
        scores = self._add_gaz_bias(scores, gate, gaz_spans_batch, W, device)
        valid  = self._valid_mask(W, word_lengths, device)

        target = torch.full((B, W, W), -100, dtype=torch.long, device=device)
        target[valid] = 0
        word_type = torch.zeros(B, W, dtype=torch.long, device=device)
        for b in range(B):
            for (s, e, t) in gold_spans_batch[b]:
                if t in self.type2idx and s < W and e < W and valid[b, s, e]:
                    target[b, s, e] = self.type2idx[t]
                    word_type[b, s:e + 1] = self.type2idx[t]

        if (self.kg_type_head is not None and self.kg_type_aux > 0
                and 'span_kg_semtype' in batch):
            L = min(self.max_span_len, batch['span_kg_semtype'].size(2))
            sem = batch['span_kg_semtype'][:, :W, :L, 0]
            kt = torch.zeros((B, W, W), dtype=torch.long, device=device)
            for l in range(L):
                idx = torch.arange(W - l, device=device)
                kt[:, idx, idx + l] = sem[:, :W - l, l]
            klog = self._last_kg_type_logits
            ktgt = torch.full_like(kt, -100)
            ktgt[valid] = kt[valid]
            aux_kt = F.cross_entropy(klog.reshape(-1, klog.size(-1)),
                                     ktgt.reshape(-1), ignore_index=-100)
        else:
            aux_kt = None

        loss = F.cross_entropy(
            scores.reshape(-1, self.num_classes), target.reshape(-1),
            weight=self.class_weights, ignore_index=-100,
        )

        if self.kg_aux_head is not None and kg_aux_weight > 0:
            kg_logits = self.kg_aux_head(kg_word_feat[:, :W])
            word_mask = torch.arange(W, device=device).view(1, W) < word_lengths.view(B, 1)
            aux_target = word_type.masked_fill(~word_mask, -100)
            aux_loss = F.cross_entropy(
                kg_logits.reshape(-1, self.num_classes), aux_target.reshape(-1),
                weight=self.class_weights, ignore_index=-100,
            )
            loss = loss + kg_aux_weight * aux_loss
        if aux_kt is not None:
            loss = loss + self.kg_type_aux * aux_kt

        if self.distill_head is not None and 'span_kg_row' in batch:
            L = self.max_span_len
            row_t = batch['span_kg_row'][:, :W, :L]
            match_t = batch['span_kg_match'][:, :W, :L]
            sty_t = batch['span_kg_semtype'][:, :W, :L]
            start_f = self.mlp_start(word_repr[:, :W])
            end_f = self.mlp_end(word_repr[:, :W])
            n_sty = self.distill_head.semtype_head.out_features

            rows, feats, stys = [], [], []
            for b in range(B):
                for (s_i, e_i, _t) in gold_spans_batch[b]:
                    l = e_i - s_i
                    if s_i >= W or e_i >= W or l >= L or match_t[b, s_i, l] == 0:
                        continue
                    rows.append(int(row_t[b, s_i, l]))
                    feats.append(torch.cat([start_f[b, s_i], end_f[b, e_i]], dim=-1))
                    oh = torch.zeros(n_sty, device=device)
                    ids = sty_t[b, s_i, l]
                    ids = ids[ids > 0] - 1
                    if ids.numel():
                        oh[ids] = 1.0
                    stys.append(oh)

            if feats:
                node_vec = self.span_kg.node_emb(
                    torch.tensor(rows, device=device, dtype=torch.long))
                loss = loss + self.distill_weight * self.distill_head.loss(
                    torch.stack(feats), node_vec, torch.stack(stys))

        return loss

    def _decode_semicrf(self, logp, valid, wlen, seg_bonus=0.0):
        NEG = float('-inf')
        dp = [NEG] * (wlen + 1)
        back = [None] * (wlen + 1)
        dp[0] = 0.0
        for k in range(1, wlen + 1):
            e = k - 1
            if dp[e] > NEG and valid[e, e]:
                cand = dp[e] + logp[e, e, 0]
                if cand > dp[k]:
                    dp[k], back[k] = cand, (e, None)
            lo = max(0, e - self.max_span_len + 1)
            for i in range(lo, e + 1):
                if dp[i] == NEG or not valid[i, e]:
                    continue
                seg = logp[i, e, 1:]
                c = int(seg.argmax()) + 1
                cand = dp[i] + float(seg.max()) + seg_bonus
                if cand > dp[k]:
                    dp[k], back[k] = cand, (i, c)

        spans, k = [], wlen
        while k > 0:
            if back[k] is None:
                break
            i, c = back[k]
            if c is not None:
                spans.append((i, k - 1, self.idx2type[c]))
            k = i
        return set(spans)

    @torch.no_grad()
    def predict(self, batch, gaz_spans_batch=None, decode='greedy',
                seg_bonus=0.0, thresh=0.5, length_penalty=0.0):
        word_repr, word_lengths, _ = self._word_repr(batch)
        device = word_repr.device
        B = word_repr.size(0)
        W = max(int(word_lengths.max().item()), 1)

        scores, gate = self._score_grid(word_repr, W, batch=batch)
        scores = self._add_gaz_bias(scores, gate, gaz_spans_batch, W, device)
        valid  = self._valid_mask(W, word_lengths, device)
        probs  = F.softmax(scores, dim=-1)
        best_p, best_c = probs.max(dim=-1)

        if decode == 'nested':
            out = []
            for b in range(B):
                n = int(word_lengths[b].item())
                keep = set()
                for i in range(n):
                    for j in range(i, min(i + self.max_span_len, n)):
                        if not valid[b, i, j]:
                            continue
                        c = int(best_c[b, i, j])
                        if c != 0 and float(best_p[b, i, j]) >= thresh:
                            keep.add((i, j, self.entity_types[c - 1]))
                out.append(keep)
            return out

        if decode == 'semicrf':
            logp = F.log_softmax(scores, dim=-1).float().cpu().numpy()
            vmask = valid.cpu().numpy()
            return [self._decode_semicrf(logp[b], vmask[b],
                                         int(word_lengths[b].item()),
                                         seg_bonus=seg_bonus)
                    for b in range(B)]

        results = []
        for b in range(B):
            wlen = int(word_lengths[b].item())
            proposals = []
            for i in range(wlen):
                for j in range(i, min(i + self.max_span_len, wlen)):
                    if not valid[b, i, j]:
                        continue
                    c = best_c[b, i, j].item()
                    if c == 0:
                        continue
                    p = best_p[b, i, j].item() - length_penalty * (j - i)
                    proposals.append((p, i, j, self.idx2type[c]))
            proposals.sort(key=lambda x: -x[0])

            chosen = []
            occupied = [False] * wlen
            for p, i, j, t in proposals:
                if any(occupied[i:j + 1]):
                    continue
                chosen.append((i, j, t))
                for k in range(i, j + 1):
                    occupied[k] = True
            results.append(set(chosen))

        return results
