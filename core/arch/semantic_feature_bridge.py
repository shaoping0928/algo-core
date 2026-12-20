"""Neuro-Symbolic Feature Bridge: Neural Continuous Representations -> Discrete Rule Signals.

Extracts strictly causal continuous representations from a frozen ``MemoryTreeQKV``
backbone (contextual semantic state, prior completed passage/topic state, retrieved
3-level tree memory payload, Shannon uncertainty, tree topic shift, and abstain mass)
and quantizes them via unsupervised spherical k-means++ and training-only quantiles
into discrete concept IDs ready for ``FeatureProfiler``, ``FeatureProposalEngine``,
and ``SparseFeatureFactorHead`` (non-gradient rule discovery, composition, and
empirical-Bayes verification).

Strictly task-agnostic and causal:
  - Zero task labels, punctuation heuristics, or semantic hardcoding.
  - Prototypes and quantile thresholds are fit ONLY on ``fit_docs`` and frozen
    for all validation and held-out test evaluations.
  - Every signal at position ``t`` depends strictly on prefix tokens ``0..t``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .memory_tree_qkv import MemoryTreeQKV


def _l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return (x / np.maximum(norms, eps)).astype(np.float32, copy=False)


def _spherical_kmeans(
    vectors: np.ndarray,
    k: int,
    *,
    n_iter: int = 15,
    max_samples: int = 24000,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic spherical k-means++ returning ``(k_eff, d)`` unit prototypes."""
    if len(vectors) == 0 or k < 1:
        d = vectors.shape[1] if vectors.ndim == 2 else 1
        return np.zeros((0, d), dtype=np.float32)
    rng = np.random.default_rng(seed)
    x = np.asarray(vectors, dtype=np.float32)
    if len(x) > max_samples:
        idx = rng.choice(len(x), size=max_samples, replace=False)
        x = x[idx]
    x = _l2_normalize(x)
    n, d = x.shape
    k_eff = min(int(k), n)

    # k-means++ initialization on cosine distance (1 - cos)
    centers = np.empty((k_eff, d), dtype=np.float32)
    first = int(rng.integers(0, n))
    centers[0] = x[first]
    best_sim = x @ centers[0]
    for c in range(1, k_eff):
        dist = np.maximum(1.0 - best_sim, 0.0).astype(np.float64)
        total = float(dist.sum())
        if total <= 1e-12:
            pick = int(rng.integers(0, n))
        else:
            probs = dist / total
            pick = int(rng.choice(n, p=probs))
        centers[c] = x[pick]
        sim_c = x @ centers[c]
        best_sim = np.maximum(best_sim, sim_c)

    # Lloyd iterations on unit sphere
    for _ in range(max(int(n_iter), 1)):
        sims = x @ centers.T  # (n, k_eff)
        labels = np.argmax(sims, axis=1)
        new_centers = np.zeros_like(centers)
        for c in range(k_eff):
            mask = labels == c
            if np.any(mask):
                mean_v = x[mask].mean(axis=0)
                norm_v = float(np.linalg.norm(mean_v))
                new_centers[c] = mean_v / norm_v if norm_v > 1e-8 else centers[c]
            else:
                # Re-seed empty cluster to farthest point from current centers
                worst = int(np.argmin(np.max(sims, axis=1)))
                new_centers[c] = x[worst]
        shift = float(np.max(np.linalg.norm(new_centers - centers, axis=1)))
        centers = new_centers
        if shift < 1e-4:
            break
    return _l2_normalize(centers)


def _residual_guided_spherical_kmeans(
    vectors: np.ndarray,
    errors: np.ndarray,
    k_target: int,
    *,
    k_init: int,
    min_split_count: int = 64,
    n_iter: int = 12,
    max_samples: int = 24000,
    seed: int = 0,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """Grow spherical prototypes on-demand by splitting highest error-mass concept buckets.

    Starts from ``k_init`` coarse prototypes and iteratively splits the bucket with the
    largest prediction-error mass (``sum(err_i)``) using error-weighted spherical 2-means.
    Low-error regions stay coarse (preserving statistical support), while high-error
    regions allocate finer concept resolution — strictly fit on training data only.
    """
    if len(vectors) == 0 or k_target < 1:
        d = vectors.shape[1] if vectors.ndim == 2 else 1
        return np.zeros((0, d), dtype=np.float32), []
    rng = np.random.default_rng(seed)
    x = np.asarray(vectors, dtype=np.float32)
    w = np.asarray(errors, dtype=np.float32).reshape(-1)
    if len(x) > max_samples:
        idx = rng.choice(len(x), size=max_samples, replace=False)
        x = x[idx]
        w = w[idx]
    x = _l2_normalize(x)
    w = np.maximum(w, 1e-4)
    n, d = x.shape
    k_goal = min(int(k_target), n)
    k0 = max(2, min(int(k_init), k_goal))

    centers = _spherical_kmeans(x, k0, n_iter=n_iter, max_samples=n, seed=seed)
    labels = np.argmax(x @ centers.T, axis=1)
    min_child = max(int(min_split_count) // 3, 12)
    blocked: set[int] = set()
    trace: List[Dict[str, float]] = []

    step = 0
    while len(centers) < k_goal:
        # Rank eligible buckets by total prediction error mass = count * mean_err
        best_c = -1
        best_pressure = -1.0
        for c in range(len(centers)):
            if c in blocked:
                continue
            mask = labels == c
            cnt = int(np.sum(mask))
            if cnt < min_split_count:
                blocked.add(c)
                continue
            pressure = float(np.sum(w[mask]))
            if pressure > best_pressure:
                best_pressure = pressure
                best_c = c
        if best_c < 0:
            break

        mask = labels == best_c
        xc = x[mask]
        wc = w[mask]
        # Error-weighted orthogonal variance seed for deterministic 2-means split
        mu = (wc[:, None] * xc).sum(axis=0)
        mu_n = float(np.linalg.norm(mu))
        mu = (mu / mu_n) if mu_n > 1e-8 else centers[best_c]
        proj = xc @ mu
        ortho_sq = np.maximum(1.0 - proj * proj, 0.0)
        i1 = int(np.argmax(wc * ortho_sq))
        c0 = xc[i1].copy()
        i2 = int(np.argmin(xc @ c0))
        c1 = xc[i2].copy()
        if float(np.dot(c0, c1)) > 0.9999:
            blocked.add(best_c)
            continue

        # 8 iterations of error-weighted spherical 2-means inside parent bucket
        sub_lbl = np.zeros(len(xc), dtype=np.int32)
        for _ in range(8):
            s0 = xc @ c0
            s1 = xc @ c1
            sub_lbl = (s1 > s0).astype(np.int32)
            m0 = sub_lbl == 0
            m1 = ~m0
            if not np.any(m0) or not np.any(m1):
                break
            v0 = (wc[m0, None] * xc[m0]).sum(axis=0)
            v1 = (wc[m1, None] * xc[m1]).sum(axis=0)
            n0, n1 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1))
            if n0 > 1e-8:
                c0 = (v0 / n0).astype(np.float32)
            if n1 > 1e-8:
                c1 = (v1 / n1).astype(np.float32)

        cnt0 = int(np.sum(sub_lbl == 0))
        cnt1 = int(np.sum(sub_lbl == 1))
        if cnt0 < min_child or cnt1 < min_child:
            blocked.add(best_c)
            continue

        step += 1
        trace.append({
            "step": step,
            "parent_bucket": int(best_c),
            "parent_count": int(len(xc)),
            "parent_mean_nll": round(float(np.mean(wc)), 4),
            "child0_count": cnt0,
            "child0_mean_nll": round(float(np.mean(wc[sub_lbl == 0])), 4),
            "child1_count": cnt1,
            "child1_mean_nll": round(float(np.mean(wc[sub_lbl == 1])), 4),
        })
        centers = np.vstack([centers, c1[None, :]])
        centers[best_c] = c0
        blocked.discard(best_c)
        labels = np.argmax(x @ centers.T, axis=1)

    # Brief error-weighted global Lloyd polish on unit sphere
    for _ in range(3):
        sims = x @ centers.T
        labels = np.argmax(sims, axis=1)
        new_c = centers.copy()
        for c in range(len(centers)):
            m = labels == c
            if np.any(m):
                v = (w[m, None] * x[m]).sum(axis=0)
                nv = float(np.linalg.norm(v))
                if nv > 1e-8:
                    new_c[c] = (v / nv).astype(np.float32)
        centers = new_c
    return _l2_normalize(centers), trace


@dataclass(frozen=True)
class SemanticBridgeConfig:
    """Configuration for unsupervised neural-to-symbolic concept quantization."""

    n_state_concepts: int = 32
    n_topic_concepts: int = 16
    n_memory_concepts: int = 16
    n_scalar_regimes: int = 4
    abstain_empty_threshold: float = 0.85
    kmeans_iters: int = 15
    max_fit_samples: int = 24000
    residual_guided_split: bool = False
    min_split_count: int = 64
    seed: int = 13

    def __post_init__(self) -> None:
        for name in (
            "n_state_concepts", "n_topic_concepts",
            "n_memory_concepts", "n_scalar_regimes",
            "kmeans_iters", "max_fit_samples", "min_split_count",
        ):
            val = getattr(self, name)
            if type(val) is not int or val < 2:
                raise ValueError(f"{name} must be an integer >= 2")
        if type(self.residual_guided_split) is not bool:
            raise ValueError("residual_guided_split must be a bool")
        if not (0.0 < float(self.abstain_empty_threshold) <= 1.0):
            raise ValueError("abstain_empty_threshold must be in (0, 1]")


class SemanticSignalBridge:
    """Quantizes causal ``MemoryTreeQKV`` internal states into discrete rule signals.

    Emitted strictly causal signal channels (all integers in ``[0, num_buckets)``):
      - ``sem_state``  (``K_state``): contextual semantic state concept from ``s_final``
      - ``sem_topic``  (``K_topic + 1``): ``0`` on first segment; ``1..K_topic`` from prior passage ``c_mat[qs-1]``
      - ``sem_mem``    (``K_mem + 1``): ``0`` when abstained/near-zero; ``1..K_mem`` from retrieved ``m_flat``
      - ``sem_uncert`` (``Q``): base prediction Shannon entropy quantile regime
      - ``sem_shift``  (``Q``): ``0`` on first segment; ``1..Q-1`` from causal ``tree_shift`` quantiles
      - ``sem_abstain``(``Q``): last-hop null-slot abstain weight quantile regime
    """

    def __init__(self, config: Optional[SemanticBridgeConfig] = None) -> None:
        self.config = config or SemanticBridgeConfig()
        self.state_centers: Optional[np.ndarray] = None
        self.topic_centers: Optional[np.ndarray] = None
        self.mem_centers: Optional[np.ndarray] = None
        self.uncert_edges: Optional[np.ndarray] = None
        self.shift_edges: Optional[np.ndarray] = None
        self.abstain_edges: Optional[np.ndarray] = None
        self.concept_examples: Dict[str, Dict[int, List[str]]] = {}
        self.split_trace: Dict[str, List[Dict[str, float]]] = {}
        self._fitted: bool = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def signal_specs(self) -> Tuple[Tuple[str, int], ...]:
        """Return ``((signal_name, num_buckets), ...)`` for ``FeatureProposalConfig``."""
        if not self._fitted:
            raise RuntimeError("SemanticSignalBridge must be fit() before querying signal_specs()")
        k_st = int(self.state_centers.shape[0]) if self.state_centers is not None else 1
        k_tp = int(self.topic_centers.shape[0]) if self.topic_centers is not None else 0
        k_mm = int(self.mem_centers.shape[0]) if self.mem_centers is not None else 0
        q = int(self.config.n_scalar_regimes)
        return (
            ("sem_state", max(k_st, 1)),
            ("sem_topic", k_tp + 1),
            ("sem_mem", k_mm + 1),
            ("sem_uncert", q),
            ("sem_shift", q),
            ("sem_abstain", q),
        )

    def fit(
        self,
        model: MemoryTreeQKV,
        fit_docs: Sequence[Sequence[int]],
        *,
        vocab: Optional[Sequence[str]] = None,
        record_examples: bool = True,
        example_window: int = 12,
    ) -> "SemanticSignalBridge":
        """Fit unsupervised prototypes & quantile edges strictly on ``fit_docs``."""
        cfg = self.config
        s_list: List[np.ndarray] = []
        s_err_list: List[np.ndarray] = []
        p_list: List[np.ndarray] = []
        p_err_list: List[np.ndarray] = []
        m_list: List[np.ndarray] = []
        m_err_list: List[np.ndarray] = []
        ent_list: List[np.ndarray] = []
        sh_list: List[np.ndarray] = []
        ab_list: List[np.ndarray] = []
        raw_snippets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[int]]] = []

        for doc in fit_docs:
            sig = model.extract_document_signals(doc)
            q_pos = sig["q_pos"]
            if len(q_pos) == 0:
                continue
            arr_d = np.asarray(doc, dtype=np.int64).reshape(-1)
            tgts = arr_d[q_pos + 1]
            rows = np.arange(len(q_pos))
            p_true = np.maximum(sig["probs"][rows, np.clip(tgts, 0, model.vocab_size - 1)], 1e-12)
            pos_err = (-np.log(p_true)).astype(np.float32)

            s_list.append(sig["s_final"])
            s_err_list.append(pos_err)
            has_p = sig["has_prev_passage"]
            if np.any(has_p):
                p_list.append(sig["prev_passage"][has_p])
                p_err_list.append(pos_err[has_p])
                sh_list.append(sig["tree_shift"][has_p])
            mem_norms = np.linalg.norm(sig["retrieved_mem"], axis=-1)
            active_m = (sig["abstain_mass"] < cfg.abstain_empty_threshold) & (mem_norms > 1e-5)
            if np.any(active_m):
                m_list.append(sig["retrieved_mem"][active_m])
                m_err_list.append(pos_err[active_m])
            ent_list.append(sig["base_entropy"])
            ab_list.append(sig["abstain_mass"])
            if record_examples and vocab is not None and len(raw_snippets) < 2500:
                raw_snippets.append((
                    q_pos, sig["s_final"], sig["prev_passage"],
                    sig["has_prev_passage"], sig["retrieved_mem"], doc,
                ))

        if not s_list:
            raise ValueError("fit_docs produced zero valid prediction positions")

        all_s = np.concatenate(s_list, axis=0)
        all_s_err = np.concatenate(s_err_list, axis=0)
        all_ent = np.concatenate(ent_list, axis=0)
        all_ab = np.concatenate(ab_list, axis=0)

        self.split_trace = {}
        if cfg.residual_guided_split:
            self.state_centers, self.split_trace["sem_state"] = _residual_guided_spherical_kmeans(
                all_s, all_s_err, cfg.n_state_concepts,
                k_init=max(4, cfg.n_state_concepts // 4),
                min_split_count=cfg.min_split_count,
                n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed,
            )
            if p_list:
                self.topic_centers, self.split_trace["sem_topic"] = _residual_guided_spherical_kmeans(
                    np.concatenate(p_list, axis=0), np.concatenate(p_err_list, axis=0),
                    cfg.n_topic_concepts,
                    k_init=max(3, cfg.n_topic_concepts // 4),
                    min_split_count=cfg.min_split_count,
                    n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed + 1,
                )
            else:
                self.topic_centers = np.zeros((0, model.config.dim), dtype=np.float32)
            if m_list:
                self.mem_centers, self.split_trace["sem_mem"] = _residual_guided_spherical_kmeans(
                    np.concatenate(m_list, axis=0), np.concatenate(m_err_list, axis=0),
                    cfg.n_memory_concepts,
                    k_init=max(3, cfg.n_memory_concepts // 4),
                    min_split_count=cfg.min_split_count,
                    n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed + 2,
                )
            else:
                self.mem_centers = np.zeros((0, model.config.dim), dtype=np.float32)
        else:
            self.state_centers = _spherical_kmeans(
                all_s, cfg.n_state_concepts,
                n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed,
            )
            if p_list:
                self.topic_centers = _spherical_kmeans(
                    np.concatenate(p_list, axis=0), cfg.n_topic_concepts,
                    n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed + 1,
                )
            else:
                self.topic_centers = np.zeros((0, model.config.dim), dtype=np.float32)

            if m_list:
                self.mem_centers = _spherical_kmeans(
                    np.concatenate(m_list, axis=0), cfg.n_memory_concepts,
                    n_iter=cfg.kmeans_iters, max_samples=cfg.max_fit_samples, seed=cfg.seed + 2,
                )
            else:
                self.mem_centers = np.zeros((0, model.config.dim), dtype=np.float32)

        q = cfg.n_scalar_regimes
        probs_q = np.linspace(0.0, 1.0, q + 1)[1:-1]
        self.uncert_edges = np.quantile(all_ent, probs_q).astype(np.float32)
        self.abstain_edges = np.quantile(all_ab, probs_q).astype(np.float32)
        if sh_list and q > 2:
            sh_probs = np.linspace(0.0, 1.0, q)[1:-1]
            self.shift_edges = np.quantile(np.concatenate(sh_list, axis=0), sh_probs).astype(np.float32)
        else:
            self.shift_edges = np.zeros(0, dtype=np.float32)

        self._fitted = True

        # Optional human-readable prototype summary from fit_docs ONLY (diagnostic, zero effect on inference)
        self.concept_examples = {}
        if record_examples and vocab is not None and raw_snippets:
            self._build_concept_examples(raw_snippets, vocab, window=example_window)
        return self

    def _build_concept_examples(
        self,
        snippets: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Sequence[int]]],
        vocab: Sequence[str],
        *,
        window: int = 12,
        top_n: int = 3,
    ) -> None:
        v_len = len(vocab)

        def _render(doc_seq: Sequence[int], pos: int) -> str:
            lo = max(0, pos - window + 1)
            ctx = "".join(vocab[int(t)] if 0 <= int(t) < v_len else "?" for t in doc_seq[lo : pos + 1])
            nxt = vocab[int(doc_seq[pos + 1])] if pos + 1 < len(doc_seq) and 0 <= int(doc_seq[pos + 1]) < v_len else ""
            return f"{ctx.replace(chr(10), '↵')}→[{nxt.replace(chr(10), '↵')}]"

        for name, centers, idx_kind in (
            ("sem_state", self.state_centers, 0),
            ("sem_topic", self.topic_centers, 1),
            ("sem_mem", self.mem_centers, 2),
        ):
            if centers is None or len(centers) == 0:
                continue
            best: Dict[int, List[Tuple[float, str]]] = {c: [] for c in range(len(centers))}
            for q_pos, s_fin, p_pass, has_p, r_mem, doc_seq in snippets:
                if idx_kind == 0:
                    vecs = _l2_normalize(s_fin)
                    valid = np.ones(len(q_pos), dtype=bool)
                elif idx_kind == 1:
                    vecs = _l2_normalize(p_pass)
                    valid = has_p
                else:
                    norms = np.linalg.norm(r_mem, axis=-1)
                    vecs = _l2_normalize(r_mem)
                    valid = norms > 1e-5
                if not np.any(valid):
                    continue
                v_idx = np.nonzero(valid)[0]
                sims = vecs[v_idx] @ centers.T
                cid = np.argmax(sims, axis=1)
                cscore = sims[np.arange(len(v_idx)), cid]
                # Keep top hits per concept
                for loc_i, c in enumerate(cid):
                    sc = float(cscore[loc_i])
                    c_int = int(c)
                    bucket_list = best[c_int]
                    if len(bucket_list) < top_n or sc > bucket_list[-1][0]:
                        text = _render(doc_seq, int(q_pos[v_idx[loc_i]]))
                        if all(text != existing[1] for existing in bucket_list):
                            bucket_list.append((sc, text))
                            bucket_list.sort(key=lambda item: -item[0])
                            if len(bucket_list) > top_n:
                                bucket_list.pop()
            offset = 0 if idx_kind == 0 else 1
            self.concept_examples[name] = {
                c + offset: [txt for _, txt in items] for c, items in best.items() if items
            }

    def describe_concept(self, signal_name: str, signal_value: int) -> List[str]:
        """Return fit-split representative context snippets for a discrete concept bucket."""
        return list(self.concept_examples.get(signal_name, {}).get(int(signal_value), ()))

    def transform_document(
        self,
        model: MemoryTreeQKV,
        doc_tokens: Sequence[int],
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Extract strictly causal ``(base_logits[T-1, V], signals[name -> int64[T-1]])``."""
        if not self._fitted:
            raise RuntimeError("SemanticSignalBridge must be fit() before transform_document()")
        arr = np.asarray(doc_tokens, dtype=np.int64).reshape(-1)
        n_pos = max(len(arr) - 1, 0)
        V = model.vocab_size
        base_logits = np.zeros((n_pos, V), dtype=np.float32)
        signals = {
            name: np.full(n_pos, -1, dtype=np.int64)
            for name, _ in self.signal_specs()
        }
        if n_pos == 0:
            return base_logits, signals

        raw = model.extract_document_signals(arr)
        q_pos = raw["q_pos"]
        if len(q_pos) == 0:
            return base_logits, signals

        base_logits[q_pos] = raw["logits"]

        # 1. sem_state: L2-normalized s_final -> nearest unit prototype
        assert self.state_centers is not None
        s_norm = _l2_normalize(raw["s_final"])
        signals["sem_state"][q_pos] = np.argmax(s_norm @ self.state_centers.T, axis=1).astype(np.int64)

        # 2. sem_topic: 0 if no prior completed passage, else 1..K_topic
        topic_ids = np.zeros(len(q_pos), dtype=np.int64)
        has_p = raw["has_prev_passage"]
        if self.topic_centers is not None and len(self.topic_centers) > 0 and np.any(has_p):
            p_norm = _l2_normalize(raw["prev_passage"][has_p])
            topic_ids[has_p] = np.argmax(p_norm @ self.topic_centers.T, axis=1).astype(np.int64) + 1
        signals["sem_topic"][q_pos] = topic_ids

        # 3. sem_mem: 0 if abstained/near-zero, else 1..K_mem
        mem_ids = np.zeros(len(q_pos), dtype=np.int64)
        mem_norms = np.linalg.norm(raw["retrieved_mem"], axis=-1)
        active_m = (raw["abstain_mass"] < self.config.abstain_empty_threshold) & (mem_norms > 1e-5)
        if self.mem_centers is not None and len(self.mem_centers) > 0 and np.any(active_m):
            m_norm = _l2_normalize(raw["retrieved_mem"][active_m])
            mem_ids[active_m] = np.argmax(m_norm @ self.mem_centers.T, axis=1).astype(np.int64) + 1
        signals["sem_mem"][q_pos] = mem_ids

        # 4. Scalar quantile regimes (fit-split thresholds only!)
        assert self.uncert_edges is not None and self.abstain_edges is not None and self.shift_edges is not None
        signals["sem_uncert"][q_pos] = np.searchsorted(self.uncert_edges, raw["base_entropy"], side="right").astype(np.int64)
        signals["sem_abstain"][q_pos] = np.searchsorted(self.abstain_edges, raw["abstain_mass"], side="right").astype(np.int64)

        shift_ids = np.zeros(len(q_pos), dtype=np.int64)
        if np.any(has_p):
            shift_ids[has_p] = np.searchsorted(self.shift_edges, raw["tree_shift"][has_p], side="right").astype(np.int64) + 1
        signals["sem_shift"][q_pos] = shift_ids

        return base_logits, signals

    def pack_documents_stream(
        self,
        model: MemoryTreeQKV,
        docs: Sequence[Sequence[int]],
        *,
        return_targets: bool = False,
    ) -> Tuple[Any, ...]:
        """Pack multiple documents with ``0``-token separators and exact per-doc neural isolation.

        Returns ``(stream_tokens, base_logits[len-1, V], signals[name -> int64[len-1]])``,
        or a 4-tuple adding ``masked_targets[len-1]`` when ``return_targets=True``.
        ``masked_targets`` sets BOTH cross-document boundary transitions
        (``doc_end -> 0`` AND ``0 -> next_doc_start``) to ``0`` so rule fitting,
        validation, entropy gating, and evaluation score strictly identical
        intra-document positions as per-document backbone evaluation.
        """
        V = model.vocab_size
        spec_names = [name for name, _ in self.signal_specs()]
        tok_parts: List[np.ndarray] = []
        log_parts: List[np.ndarray] = []
        tgt_parts: List[np.ndarray] = []
        sig_parts: Dict[str, List[np.ndarray]] = {name: [] for name in spec_names}

        sep_tok = np.zeros(1, dtype=np.int64)
        sep_log = np.zeros((2, V), dtype=np.float32)
        sep_tgt = np.zeros(2, dtype=np.int64)
        sep_sig = np.full(2, -1, dtype=np.int64)

        valid_docs = [np.asarray(d, dtype=np.int64).reshape(-1) for d in docs if len(d) >= 2]
        for idx, arr in enumerate(valid_docs):
            b_log, sigs = self.transform_document(model, arr)
            if idx > 0:
                tok_parts.append(sep_tok)
                log_parts.append(sep_log)
                tgt_parts.append(sep_tgt)
                for name in spec_names:
                    sig_parts[name].append(sep_sig)
            tok_parts.append(arr)
            log_parts.append(b_log)
            tgt_parts.append(np.where((arr[1:] > 0) & (arr[1:] < V), arr[1:], 0).astype(np.int64))
            for name in spec_names:
                sig_parts[name].append(sigs[name])

        if not tok_parts:
            empty_res = (
                np.zeros(0, dtype=np.int64),
                np.zeros((0, V), dtype=np.float32),
                {name: np.zeros(0, dtype=np.int64) for name in spec_names},
            )
            return (*empty_res, np.zeros(0, dtype=np.int64)) if return_targets else empty_res
        stream = np.concatenate(tok_parts, axis=0)
        base_logits = np.concatenate(log_parts, axis=0)
        targets = np.concatenate(tgt_parts, axis=0)
        signals = {name: np.concatenate(sig_parts[name], axis=0) for name in spec_names}
        assert len(base_logits) == len(stream) - 1
        assert len(targets) == len(stream) - 1
        if return_targets:
            return stream, base_logits, signals, targets
        return stream, base_logits, signals

    def make_live_provider(
        self,
        model: MemoryTreeQKV,
        *,
        precomputed: Optional[Sequence[Tuple[np.ndarray, Dict[str, np.ndarray]]]] = None,
    ) -> Callable[[np.ndarray], Dict[str, np.ndarray]]:
        """Build a ``signal_provider`` callable for ``FeatureProfiler(signal_provider=...)``.

        Checks optional ``precomputed`` streams in O(1) first (preserving per-document
        boundary isolation for packed multi-doc streams), and falls back to causal
        live ``transform_document(model, tokens)`` on any unseen single document.
        """
        lookup: Dict[Tuple[int, int], Dict[str, np.ndarray]] = {}
        if precomputed is not None:
            for stream, sigs in precomputed:
                arr = np.asarray(stream, dtype=np.int64).reshape(-1)
                lookup[(len(arr), hash(arr.tobytes()))] = sigs

        def _provider(tokens: np.ndarray) -> Dict[str, np.ndarray]:
            arr = np.asarray(tokens, dtype=np.int64).reshape(-1)
            key = (len(arr), hash(arr.tobytes()))
            hit = lookup.get(key)
            if hit is not None:
                return hit
            _, sigs = self.transform_document(model, arr)
            return sigs

        return _provider


def _logits_to_probs_f32(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float32)
    sh = x - x.max(axis=-1, keepdims=True)
    ex = np.exp(np.clip(sh, -30.0, 0.0))
    return (ex / np.maximum(ex.sum(axis=-1, keepdims=True), 1e-12)).astype(np.float32, copy=False)


def internalize_verified_rules(
    model: MemoryTreeQKV,
    adapt_docs: Sequence[Sequence[int]],
    rule_teacher_logits_or_probs: Sequence[np.ndarray],
    *,
    is_logits: bool = True,
    replay_docs: Sequence[Sequence[int]] = (),
    adapt_soft_weight: float = 0.7,
    replay_soft_weight: float = 0.85,
    epochs: int = 2,
    lr: float = 2e-4,
    docs_per_step: int = 32,
    max_tokens_per_step: int = 2048,
    use_gpu: bool = False,
    seed: int = 7,
) -> Dict[str, object]:
    """Internalize validated symbolic rule distributions into ``MemoryTreeQKV`` fast weights.

    Closes the reverse half of the Fast-Intuition <-> Slow-Rule co-evolution loop:
      - On ``adapt_docs``: distills the EB-shrunk, validation-promoted rule teacher
        distribution (``adapt_soft_weight``) blended with ground-truth tokens
        (``1 - adapt_soft_weight``).
      - On ``replay_docs``: anchors predictions to the pre-update frozen neural
        distribution (``replay_soft_weight`` KL retention + ``1 - replay_soft_weight``
        ground truth) to prevent catastrophic forgetting of prior domains.
    """
    if len(adapt_docs) != len(rule_teacher_logits_or_probs):
        raise ValueError("adapt_docs and rule_teacher_logits_or_probs length mismatch")

    all_docs: List[Sequence[int]] = []
    all_teachers: List[Optional[np.ndarray]] = []
    all_weights: List[float] = []

    for doc, teacher in zip(adapt_docs, rule_teacher_logits_or_probs):
        if len(doc) < 2:
            continue
        t_prob = _logits_to_probs_f32(teacher) if is_logits else np.asarray(teacher, dtype=np.float32)
        all_docs.append(doc)
        all_teachers.append(t_prob)
        all_weights.append(float(adapt_soft_weight))

    # Capture pre-update frozen anchor probabilities on replay documents
    n_replay = 0
    for rdoc in replay_docs:
        if len(rdoc) < 2:
            continue
        sig = model.extract_document_signals(rdoc)
        n_pos = len(rdoc) - 1
        p_anchor = np.zeros((n_pos, model.vocab_size), dtype=np.float32)
        if len(sig["q_pos"]) > 0:
            p_anchor[sig["q_pos"]] = sig["probs"]
        all_docs.append(rdoc)
        all_teachers.append(p_anchor)
        all_weights.append(float(replay_soft_weight))
        n_replay += 1

    orig_cfg = model.config
    model.config = replace(orig_cfg, lr=float(lr))
    try:
        loss_hist = model.fit_documents(
            all_docs,
            teacher_probs_list=all_teachers,
            teacher_weights=all_weights,
            epochs=int(epochs),
            docs_per_step=int(docs_per_step),
            max_tokens_per_step=int(max_tokens_per_step),
            seed=int(seed),
            cosine_lr=(epochs > 1),
            use_gpu=bool(use_gpu),
        )
    finally:
        model.config = orig_cfg

    return {
        "loss_hist": [round(float(x), 5) for x in loss_hist],
        "n_adapt_docs": len(all_docs) - n_replay,
        "n_replay_docs": n_replay,
        "adapt_soft_weight": float(adapt_soft_weight),
        "replay_soft_weight": float(replay_soft_weight),
        "epochs": int(epochs),
        "lr": float(lr),
    }
