"""Similarity index over Vietnamese terms (character n-gram TF-IDF, FAISS), used when the UMLS dictionary lookup has
no exact match.
"""
import json
import pickle
import unicodedata
import re
import numpy as np
from pathlib import Path

import config as C

_sklearn = None
_faiss   = None


def _get_sklearn():
    global _sklearn
    if _sklearn is None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.preprocessing import normalize
        _sklearn = (TfidfVectorizer, normalize)
    return _sklearn


def _get_faiss():
    global _faiss
    if _faiss is None:
        import faiss
        _faiss = faiss
    return _faiss


def _normalize_text(text):
    text = text.lower().strip()
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r"\s+", " ", text)
    return text


class VISimilarityIndex:

    DEFAULT_THRESHOLD = 0.45

    def __init__(self, vi_synonym_path: str, threshold: float = DEFAULT_THRESHOLD,
                 cache_path: str = None):
        self.threshold    = threshold
        self.terms        = []
        self.semtypes     = []
        self.cui_idxs     = []
        self._cui_strings = []
        self.vectorizer   = None
        self._faiss_index = None
        self._dim         = None

        cache = Path(cache_path) if cache_path else \
                Path(vi_synonym_path).with_suffix('.vi_sim_cache.pkl')

        if cache.exists():
            self._load_cache(cache)
        else:
            self._build(vi_synonym_path)
            self._save_cache(cache)


    def _build(self, vi_synonym_path: str):
        TfidfVectorizer, normalize = _get_sklearn()
        faiss = _get_faiss()

        seen = {}
        with open(vi_synonym_path, encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                cui_str  = d.get("cui", "") or ""
                sem_list = d.get("semantic_types", []) or []
                semtype_idx = (C.SEMTYPE2IDX.get(sem_list[0], C.NUM_SEM_TYPES - 1)
                               if sem_list else C.NUM_SEM_TYPES - 1)
                for vt in d.get("vi_terms_existing", []) or []:
                    if not vt:
                        continue
                    norm = _normalize_text(vt)
                    if norm and norm not in seen:
                        seen[norm] = (semtype_idx, cui_str)

        self.terms        = list(seen.keys())
        self.semtypes     = [seen[t][0] for t in self.terms]
        self._cui_strings = [seen[t][1] for t in self.terms]

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            max_features=200_000,
            sublinear_tf=True,
        )
        matrix = self.vectorizer.fit_transform(self.terms).astype(np.float32)
        matrix = normalize(matrix, norm="l2")
        dense  = matrix.toarray()

        self._dim = dense.shape[1]
        index = faiss.IndexFlatIP(self._dim)
        index.add(dense)
        self._faiss_index = index

        print(f"[VISimilarityIndex] built: {len(self.terms):,} VI terms, "
              f"vocab={self._dim:,}, default threshold={self.threshold}")


    def resolve_cui_idxs(self, cui2idx: dict):
        self.cui_idxs = [cui2idx.get(s, 0) for s in self._cui_strings]


    def lookup(self, span_text: str):
        if not self._faiss_index or not self.terms:
            return C.NUM_SEM_TYPES - 1, 0

        _, normalize = _get_sklearn()
        norm = _normalize_text(span_text)
        if not norm:
            return C.NUM_SEM_TYPES - 1, 0

        vec = self.vectorizer.transform([norm]).astype(np.float32)
        vec = normalize(vec, norm="l2").toarray()

        scores, indices = self._faiss_index.search(vec, k=1)
        score = float(scores[0, 0])
        idx   = int(indices[0, 0])

        if score >= self.threshold and idx >= 0:
            cui_idx = self.cui_idxs[idx] if self.cui_idxs else 0
            return self.semtypes[idx], cui_idx

        return C.NUM_SEM_TYPES - 1, 0

    def batch_lookup_cui(self, phrases: list, chunk_size: int = 512):
        if not self._faiss_index or not self.terms or not phrases:
            return [''] * len(phrases)

        _, normalize = _get_sklearn()
        norms      = [_normalize_text(p) for p in phrases]
        empty_mask = [not n for n in norms]
        safe_norms = [n if n else "unk" for n in norms]

        results = [None] * len(phrases)
        for start in range(0, len(safe_norms), chunk_size):
            chunk = safe_norms[start:start + chunk_size]
            mat   = self.vectorizer.transform(chunk).astype(np.float32)
            mat   = normalize(mat, norm="l2").toarray()
            scores, indices = self._faiss_index.search(mat, k=1)
            for j, (score_row, idx_row) in enumerate(zip(scores, indices)):
                gi = start + j
                if empty_mask[gi]:
                    results[gi] = ''
                    continue
                score = float(score_row[0])
                idx   = int(idx_row[0])
                if score >= self.threshold and idx >= 0 and self._cui_strings:
                    results[gi] = self._cui_strings[idx]
                else:
                    results[gi] = ''
        return results

    def batch_lookup(self, phrases: list, chunk_size: int = 512):
        default = (C.NUM_SEM_TYPES - 1, 0)
        if not self._faiss_index or not self.terms or not phrases:
            return [default] * len(phrases)

        _, normalize = _get_sklearn()
        norms      = [_normalize_text(p) for p in phrases]
        empty_mask = [not n for n in norms]
        safe_norms = [n if n else "unk" for n in norms]

        results = [None] * len(phrases)
        for start in range(0, len(safe_norms), chunk_size):
            chunk = safe_norms[start:start + chunk_size]
            mat   = self.vectorizer.transform(chunk).astype(np.float32)
            mat   = normalize(mat, norm="l2").toarray()
            scores, indices = self._faiss_index.search(mat, k=1)
            for j, (score_row, idx_row) in enumerate(zip(scores, indices)):
                gi = start + j
                if empty_mask[gi]:
                    results[gi] = default
                    continue
                score = float(score_row[0])
                idx   = int(idx_row[0])
                if score >= self.threshold and idx >= 0:
                    cui_idx = self.cui_idxs[idx] if self.cui_idxs else 0
                    results[gi] = (self.semtypes[idx], cui_idx)
                else:
                    results[gi] = default
        return results


    def calibrate_threshold(
        self,
        positive_pairs,
        negative_phrases=None,
        thresholds=None,
    ):
        _, normalize = _get_sklearn()

        thresholds = thresholds or list(np.arange(0.0, 1.01, 0.05))

        pos_phrases = [_normalize_text(p) for p, _ in positive_pairs]
        pos_cuis    = [c for _, c in positive_pairs]

        all_phrases = pos_phrases + (
            [_normalize_text(p) for p in negative_phrases] if negative_phrases else []
        )
        mat  = self.vectorizer.transform(all_phrases).astype(np.float32)
        mat  = normalize(mat, norm="l2").toarray()
        n_pos = len(pos_phrases)
        n_neg = len(negative_phrases) if negative_phrases else 0

        scores_all, idx_all = self._faiss_index.search(mat, k=1)
        scores_all = scores_all[:, 0]
        idx_all    = idx_all[:, 0]

        retrieved_cuis = [
            (self._cui_strings[i] if self._cui_strings and i >= 0 else "")
            for i in idx_all
        ]

        results = []
        for T in thresholds:
            tp = fp = fn = 0
            for i in range(n_pos):
                retrieved = scores_all[i] >= T
                correct   = retrieved_cuis[i] == pos_cuis[i]
                if retrieved and correct:
                    tp += 1
                elif retrieved and not correct:
                    fp += 1
                elif not retrieved:
                    fn += 1

            for i in range(n_pos, n_pos + n_neg):
                if scores_all[i] >= T:
                    fp += 1

            prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
            rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            results.append((T, prec, rec, f1, tp, fp, fn))

        best_idx = max(range(len(results)), key=lambda i: results[i][3])
        rec_T    = results[best_idx][0]

        print(f"\n{'Threshold':>9}  {'Precision':>9}  {'Recall':>7}  {'F1':>7}  "
              f"{'TP':>5}  {'FP':>5}  {'FN':>5}")
        print("-" * 60)
        for T, prec, rec, f1, tp, fp, fn in results:
            marker = " <-- best" if T == rec_T else ""
            print(f"{T:>9.2f}  {prec:>9.4f}  {rec:>7.4f}  {f1:>7.4f}  "
                  f"{tp:>5}  {fp:>5}  {fn:>5}{marker}")
        print(f"\nRecommended threshold = {rec_T:.2f}  (F1={results[best_idx][3]:.4f})")

        return {
            "thresholds": [r[0] for r in results],
            "precision":  [r[1] for r in results],
            "recall":     [r[2] for r in results],
            "f1":         [r[3] for r in results],
            "recommended_threshold": rec_T,
        }


    def _save_cache(self, path: Path):
        import faiss
        payload = {
            "terms":        self.terms,
            "semtypes":     self.semtypes,
            "_cui_strings": self._cui_strings,
            "vectorizer":   self.vectorizer,
            "dim":          self._dim,
            "index_bytes":  faiss.serialize_index(self._faiss_index).tobytes(),
        }
        with open(path, "wb") as f:
            pickle.dump(payload, f)
        print(f"[VISimilarityIndex] cache saved → {path}")

    def _load_cache(self, path: Path):
        import faiss
        with open(path, "rb") as f:
            payload = pickle.load(f)
        self.terms        = payload["terms"]
        self.semtypes     = payload["semtypes"]
        self._cui_strings = payload.get("_cui_strings", [])
        self.vectorizer   = payload["vectorizer"]
        self._dim         = payload["dim"]
        buf = np.frombuffer(payload["index_bytes"], dtype=np.uint8)
        self._faiss_index = faiss.deserialize_index(buf)
        self.cui_idxs     = []
        print(f"[VISimilarityIndex] loaded from cache: {len(self.terms):,} terms, "
              f"threshold={self.threshold}")
