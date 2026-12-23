"""PhoBERT + transition embedding + CRF model, used by train.py."""
import patch_env
import torch
import torch.nn as nn
from torchcrf import CRF
from transformers import AutoModel

import config as C


class TransitionNER(nn.Module):

    def __init__(self, bert_model=C.BERT_MODEL, num_cuis=0):
        super().__init__()
        self.bert      = AutoModel.from_pretrained(bert_model)
        H              = self.bert.config.hidden_size
        num_bio        = len(C.BIO_LABELS)
        num_trans      = len(C.TRANS_LABELS)

        self.umls_emb  = nn.Embedding(C.NUM_SEM_TYPES, C.UMLS_EMB_DIM)

        self.num_cuis  = num_cuis
        cui_in_dim     = C.CUI_EMB_DIM if num_cuis > 0 else 0
        if num_cuis > 0:
            self.cui_emb = nn.Embedding(num_cuis + 1, C.CUI_EMB_DIM, padding_idx=0)

        self.op_emb    = nn.Embedding(C.NUM_OPS,         C.TRANS_EMB_DIM, padding_idx=0)
        self.etype_emb = nn.Embedding(C.NUM_ETYPE_SLOTS, C.TRANS_EMB_DIM, padding_idx=0)

        self.register_buffer('trans_op_idx',    torch.tensor(C.TRANS_OP_IDX,    dtype=torch.long))
        self.register_buffer('trans_etype_idx', torch.tensor(C.TRANS_ETYPE_IDX, dtype=torch.long))

        self.drop = nn.Dropout(0.1)

        self.proj = nn.Linear(H + C.UMLS_EMB_DIM + cui_in_dim + C.TRANS_EMB_DIM, H)

        self.bio_head  = nn.Linear(H, num_bio)
        self.crf       = CRF(num_bio, batch_first=True)

        self.trans_head = nn.Linear(H, num_trans)


    def _bert_hidden(self, batch):
        out = self.bert(
            batch['input_ids'],
            batch['attention_mask'],
            batch.get('token_type_ids'),
        )
        return out.last_hidden_state

    def _trans_emb(self, trans_ids):
        op_idx    = self.trans_op_idx[trans_ids]
        etype_idx = self.trans_etype_idx[trans_ids]
        return self.op_emb(op_idx) + self.etype_emb(etype_idx)

    def _fuse(self, bert_h, batch, trans_ids):
        umls_feat  = self.umls_emb(batch['umls_ids'])
        trans_feat = self._trans_emb(trans_ids)
        parts = [bert_h, umls_feat]
        if self.num_cuis > 0:
            parts.append(self.cui_emb(batch['cui_ids']))
        parts.append(trans_feat)
        fused = torch.cat(parts, dim=-1)
        return self.drop(torch.tanh(self.proj(fused)))


    def forward(self, batch, sampling_rate=0.0):
        bert_h     = self._bert_hidden(batch)
        mask       = batch['attention_mask'].bool()
        word_start = batch['word_start']
        trans_gold = batch['trans_labels']

        trans_emit = self.trans_head(bert_h)
        active     = word_start & mask
        trans_loss = nn.functional.cross_entropy(
            trans_emit[active], trans_gold[active]
        ) if active.any() else torch.tensor(0.0, device=bert_h.device)

        if sampling_rate > 0.0:
            with torch.no_grad():
                trans_pred = trans_emit.argmax(dim=-1)
            use_pred   = torch.rand_like(trans_gold.float()) < sampling_rate
            trans_cond = torch.where(use_pred, trans_pred, trans_gold)
        else:
            trans_cond = trans_gold

        fused_h  = self._fuse(bert_h, batch, trans_cond)
        bio_emit = self.bio_head(fused_h)
        crf_loss = -self.crf(bio_emit, batch['bio_labels'], mask=mask, reduction='mean')

        total = crf_loss + C.TRANS_LOSS_W * trans_loss
        return total, crf_loss, trans_loss


    @torch.no_grad()
    def predict(self, batch):
        bert_h  = self._bert_hidden(batch)
        mask    = batch['attention_mask'].bool()

        trans_pred = self.trans_head(bert_h).argmax(dim=-1)

        fused_h  = self._fuse(bert_h, batch, trans_pred)
        bio_emit = self.bio_head(fused_h)
        pred_ids = self.crf.decode(bio_emit, mask=mask)

        word_start = batch['word_start']
        bio_labels = batch['bio_labels']
        all_preds, all_golds = [], []
        for i, seq in enumerate(pred_ids):
            pred_w, gold_w = [], []
            for j in range(len(seq)):
                if j < word_start.size(1) and word_start[i, j].item():
                    pred_w.append(C.IDX2BIO[seq[j]])
                    gold_w.append(C.IDX2BIO[bio_labels[i, j].item()])
            all_preds.append(pred_w)
            all_golds.append(gold_w)
        return all_preds, all_golds
