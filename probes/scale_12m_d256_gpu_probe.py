"""Clean 13M-Char Scale-Up Probe: Regularized dim=256 3-Level Deep MemoryTreeQKV on RX 9070 XT GPU.

Addresses the Chinchilla data-to-parameter bottleneck discovered in deep_tree_d256_gpu_probe.py
(where 3.56M params on 1.68M chars = 0.47 tok/param overfit stories & OOD wiki_zhihu):
  1. Scales clean, modern-Chinese unique training text ~8x from 1.68M -> ~13M unique chars
     (strictly disjoint from all 6 blind test splits & dev splits; wiki_zhihu_prose remains
     100% unseen 0-training-char OOD!).
  2. Enables opt-in regularization & stability upgrades:
     - Inverted residual/FFN dropout (dropout=0.10, strictly OFF at inference)
     - Exact GPU global L2 gradient-norm clipping (grad_clip=5.0)
     - Step-level linear LR warmup (warmup_steps=150) + cosine decay
     - Low-RAM lightweight GPU document prep (~10x less host RAM on 100k+ docs)
  3. Expands clean Chinese vocab from 2,560 -> 3,840 (~99.6%+ coverage, ~4.22M params,
     16.9 MB weights — still >2x smaller than old 9M RC-v2).

Supports ``--smoke`` for a 5-second end-to-end verification before full GPU training.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import json
import math
from pathlib import Path
import pickle
import re
import sys
import time
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REAL_ZH = ROOT / "results" / "real_zh_v1"
DATA_DIR = Path(r"C:\workspace\code\data")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.arch.context_features import ContextFeatureConfig, ContextFeatureModel  # noqa: E402
from core.arch.memory_tree_qkv import MemoryTreeQKV, MemoryTreeQKVConfig  # noqa: E402
from probes.crosswoz_full_stack_scale_probe import _eval_docs_probs, _load_jsonl  # noqa: E402
from probes.deep_tree_backbone_continue_probe import _generate_guarded  # noqa: E402
from probes.deep_tree_backbone_multitopic_probe import _fit_copy_on_dev  # noqa: E402
from probes.memory_tree_vs_transformer_arena import _tree_eval_probs, _tree_param_count  # noqa: E402
from probes.multitopic_balanced_full_stack_probe import (  # noqa: E402
    _build_balanced_splits,
    _encode_texts,
    _load_tianji_file,
)
from probes.multitopic_balanced_v2_probe import _blend_context  # noqa: E402

PREV_9EP_JSON = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_probe.json"
PREV_D256_JSON = ROOT / "results" / "structured_text" / "deep_tree_d256_multitopic_10ep_probe.json"
PREV_D256_13M_JSON = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_probe.json"
PREV_V2_JSON = ROOT / "results" / "structured_text" / "multitopic_balanced_v2_probe.json"
REF_2560_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_backbone_multitopic_9ep_model.pkl"
OUT_BUNDLE = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_model.pkl"
OUT_JSON = ROOT / "results" / "structured_text" / "deep_tree_d256_13m_probe.json"

_TRAD_MARKERS = set("們這來時會個說國為過還對學開關點實車機長門問間見聽書寫買賣錢麼隻惡讓牠著")
_BAD_SUBSTRINGS = ("http://", "https://", "```", "\\frac", "\\sum", "\\begin", "<img", "www.")
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL)
_MD_JUNK_RE = re.compile(r"[#*`>|]+")
_WS_RE = re.compile(r"[ \t\r]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_CHAPTER_LINE_RE = re.compile(r"^\s*(?:第[一二三四五六七八九十百千万零〇\d]+[章节回卷部篇节].{0,24}|[一二三四五六七八九十百千万零〇\d]{1,6})\s*$")


def _is_cjk(ch: str) -> bool:
    o = ord(ch)
    return 0x4E00 <= o <= 0x9FFF


def _clean_text(text: str) -> str:
    t = text.replace("\ufeff", "").replace("\u200b", "").replace("\u3000", " ").replace("\r\n", "\n").replace("\r", "\n")
    t = _WS_RE.sub(" ", t)
    t = _MULTI_NL_RE.sub("\n\n", t).strip()
    return t


def _is_clean_modern_zh(text: str, *, min_len: int = 24, max_len: int = 420, min_cjk_ratio: float = 0.62) -> bool:
    n = len(text)
    if n < min_len or n > max_len:
        return False
    low = text.lower()
    for bad in _BAD_SUBSTRINGS:
        if bad in low:
            return False
    if any(ch in _TRAD_MARKERS for ch in text):
        return False
    cjk = sum(1 for ch in text if _is_cjk(ch))
    if cjk / float(n) < min_cjk_ratio:
        return False
    ascii_letters = sum(1 for ch in text if ("a" <= ch <= "z") or ("A" <= ch <= "Z"))
    if ascii_letters / float(n) > 0.08:
        return False
    return True


def _chunk_paragraphs(raw: str, *, min_len: int = 90, max_len: int = 340) -> List[str]:
    """Pack consecutive clean paragraphs into 90..340-char coherent chunks (stripping chapter headings & BOM)."""
    paras = []
    for p in raw.split("\n"):
        cp = _clean_text(p)
        if not cp or _CHAPTER_LINE_RE.match(cp):
            continue
        paras.append(cp)
    out: List[str] = []
    buf: List[str] = []
    cur_len = 0
    for p in paras:
        if len(p) > max_len:
            if cur_len >= min_len:
                out.append("\n".join(buf))
            buf, cur_len = [], 0
            # Split long paragraph cleanly on sentence endings
            start = 0
            while start < len(p):
                end = min(start + max_len, len(p))
                if end < len(p):
                    cut = max(p.rfind("。", start + min_len, end), p.rfind("！", start + min_len, end), p.rfind("？", start + min_len, end))
                    if cut > start:
                        end = cut + 1
                piece = p[start:end].strip()
                if len(piece) >= min_len:
                    out.append(piece)
                start = end
            continue
        if cur_len + len(p) + (1 if buf else 0) > max_len:
            if cur_len >= min_len:
                out.append("\n".join(buf))
            buf = [p]
            cur_len = len(p)
        else:
            buf.append(p)
            cur_len += len(p) + (1 if len(buf) > 1 else 0)
    if cur_len >= min_len:
        out.append("\n".join(buf))
    return out


def _fingerprint(text: str) -> str:
    return text.strip()[:48]


def _collect_budget(
    candidates: Sequence[str],
    budget_chars: int,
    banned_fps: Set[str],
    seen_fps: Set[str],
    *,
    rng: np.random.Generator,
    shuffle: bool = True,
) -> List[str]:
    idx = rng.permutation(len(candidates)) if shuffle else np.arange(len(candidates))
    out: List[str] = []
    tot = 0
    for i in idx:
        t = candidates[int(i)]
        fp = _fingerprint(t)
        if fp in banned_fps or fp in seen_fps:
            continue
        seen_fps.add(fp)
        out.append(t)
        tot += len(t)
        if tot >= budget_chars:
            break
    return out


def _load_tianji_full_train(banned_fps: Set[str], seen_fps: Set[str], budget: int, rng: np.random.Generator) -> List[str]:
    pool: List[str] = []
    tj_dir = DATA_DIR / "tianji"
    # 1. Existing JSON dialogue sets (disjoint from etiquette[:150] test and dev via banned_fps)
    for jname in (
        "tianji-etiquette-chinese-v0.1.json",
        "tianji-awkwardness-chinese-v0.1.json",
        "tianji-wishes-chinese-v0.1.json",
        "tianji-wishes-chinese-v0.2.json",
        "tianji_dataset_all_0504.json",
    ):
        for txt in _load_tianji_file(jname):
            c = _clean_text(txt)
            if _is_clean_modern_zh(c, min_len=24, max_len=420, min_cjk_ratio=0.58):
                pool.append(c)
    # 2. Practical communication / etiquette RAG .txt guides
    for p in sorted(tj_dir.rglob("*.txt")):
        if ".git" in p.parts:
            continue
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        for ch in _chunk_paragraphs(raw, min_len=80, max_len=340):
            if _is_clean_modern_zh(ch, min_len=80, max_len=360, min_cjk_ratio=0.65):
                pool.append(ch)
    return _collect_budget(pool, budget, banned_fps, seen_fps, rng=rng, shuffle=True)


def _load_qjd_clean(banned_fps: Set[str], seen_fps: Set[str], budget: int, rng: np.random.Generator) -> List[str]:
    p = DATA_DIR / "qjd" / "train.jsonl"
    if not p.is_file():
        return []
    pool: List[str] = []
    cap_scan = max(budget * 3, 600_000)
    scanned_chars = 0
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            q = _clean_text(str(r.get("question", "")))
            a = _clean_text(str(r.get("answer", "")))
            if not q or not a:
                continue
            txt = f"{q}\n{a}"
            if _is_clean_modern_zh(txt, min_len=24, max_len=360, min_cjk_ratio=0.62):
                pool.append(txt)
                scanned_chars += len(txt)
                if scanned_chars >= cap_scan:
                    break
    return _collect_budget(pool, budget, banned_fps, seen_fps, rng=rng, shuffle=True)


def _load_muice_clean(banned_fps: Set[str], seen_fps: Set[str], budget: int, rng: np.random.Generator) -> List[str]:
    pool: List[str] = []
    mu_dir = DATA_DIR / "muice"
    for fname in ("train.jsonl", "Customized/wikihow.jsonl"):
        p = mu_dir / fname
        if not p.is_file():
            continue
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                turns: List[str] = []
                for turn in r.get("conversation", []):
                    h = _clean_text(str(turn.get("human", "")))
                    a = _clean_text(str(turn.get("assistant", "")))
                    if h and not h.startswith("<"):
                        turns.append(h)
                    if a:
                        turns.append(a)
                txt = "\n".join(turns)
                if _is_clean_modern_zh(txt, min_len=24, max_len=380, min_cjk_ratio=0.60):
                    pool.append(txt)
    return _collect_budget(pool, budget, banned_fps, seen_fps, rng=rng, shuffle=True)


def _load_modern_novels_clean(banned_fps: Set[str], seen_fps: Set[str], budget: int, rng: np.random.Generator) -> List[str]:
    """Load clean modern-vernacular Chinese fiction chunks (high common-char density, zero classical)."""
    nov_dir = DATA_DIR / "novels"
    if not nov_dir.is_dir():
        return []
    files = sorted(nov_dir.rglob("*.txt"))
    # Prefer modern/20th-century vernacular works (avoid classical/semi-classical late-Qing diction)
    skip_keywords = ("官场现形记", "老残游记", "孽海花", "二十年目睹", "红楼", "水浒", "三国", "西游", "聊斋", "儒林外史", "金瓶梅", "封神")
    selected = [p for p in files if not any(k in p.name for k in skip_keywords)]
    perm = rng.permutation(len(selected))
    pool: List[str] = []
    cap_pool = max(budget * 2, 500_000)
    tot_pool = 0
    for idx in perm:
        p = selected[int(idx)]
        try:
            raw = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        chunks = _chunk_paragraphs(raw, min_len=110, max_len=340)
        # Take at most ~140k chars per book so no single author dominates
        book_tot = 0
        c_perm = rng.permutation(len(chunks))
        for ci in c_perm:
            ch = chunks[int(ci)]
            if _is_clean_modern_zh(ch, min_len=110, max_len=350, min_cjk_ratio=0.75):
                pool.append(ch)
                book_tot += len(ch)
                tot_pool += len(ch)
                if book_tot >= 140_000 or tot_pool >= cap_pool:
                    break
        if tot_pool >= cap_pool:
            break
    return _collect_budget(pool, budget, banned_fps, seen_fps, rng=rng, shuffle=True)


def _load_dsr1_clean_qa(banned_fps: Set[str], seen_fps: Set[str], budget: int, rng: np.random.Generator) -> List[str]:
    """Load clean everyday Chinese QA/story answers from dsr1-sft (coig/neo & xhs ONLY; zero zhihu/math/code!)."""
    p = DATA_DIR / "dsr1-sft" / "distill_r1_110k_sft.jsonl"
    if not p.is_file():
        return []
    allowed_repos = ("coig/neo", "xhs/xhs")
    pool: List[str] = []
    cap_pool = max(budget * 2, 400_000)
    tot_pool = 0
    with p.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            repo = str(r.get("repo_name", ""))
            if repo not in allowed_repos:
                continue
            score = r.get("score")
            if isinstance(score, (int, float)) and score < 7:
                continue
            inst = _clean_text(str(r.get("instruction", "")))
            inp = _clean_text(str(r.get("input", "")))
            out = str(r.get("output", ""))
            out = _THINK_RE.sub("", out)
            out = _MD_JUNK_RE.sub("", out)
            out = _clean_text(out)
            if not inst or not out or "$" in inst or "$" in out or "代码" in inst or "Python" in inst or "python" in inst:
                continue
            q_part = f"{inst}\n{inp}" if inp else inst
            # Keep crisp medium-length clean responses (or clean first 280 chars at sentence boundary)
            if len(out) > 300:
                cut = max(out.rfind("。", 120, 300), out.rfind("！", 120, 300), out.rfind("？", 120, 300))
                if cut <= 0:
                    continue
                out = out[: cut + 1]
            txt = f"{q_part}\n{out}"
            if _is_clean_modern_zh(txt, min_len=40, max_len=380, min_cjk_ratio=0.65):
                pool.append(txt)
                tot_pool += len(txt)
                if tot_pool >= cap_pool:
                    break
    return _collect_budget(pool, budget, banned_fps, seen_fps, rng=rng, shuffle=True)


def build_13m_zero_leakage_corpus(*, smoke: bool = False) -> Dict[str, object]:
    """Build ~13M clean modern-Chinese training pool strictly disjoint from all 6 blind test + dev splits."""
    rng = np.random.default_rng(2026)
    base_splits = _build_balanced_splits()
    dev_tr_texts: List[str] = list(base_splits["dev_tr"])
    dev_es_texts: List[str] = list(base_splits["dev_es"])
    test_topics = base_splits["test_topics"]

    # Build strict ban-set from ALL 6 blind test splits + dev_tr + dev_es!
    banned_fps: Set[str] = set()
    for t in dev_tr_texts + dev_es_texts:
        banned_fps.add(_fingerprint(t))
    for _, _, tlist in test_topics:
        for t in tlist:
            banned_fps.add(_fingerprint(t))

    seen_fps: Set[str] = set()
    scale = 0.015 if smoke else 1.0

    # 1. CrossWOZ FULL train (~2.1M chars)
    cw_all = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "crosswoz_train.jsonl")]
    cw_tr = _collect_budget(cw_all, int(2_200_000 * scale), banned_fps, seen_fps, rng=rng, shuffle=True)

    # 2. C3 FULL train (~366k chars)
    c3_all = [r["text"] for r in _load_jsonl(REAL_ZH / "dialogues" / "c3_train.jsonl")]
    c3_tr = _collect_budget(c3_all, int(400_000 * scale), banned_fps, seen_fps, rng=rng, shuffle=True)

    # 3. Stories original train (disjoint from st_test/dev via banned_fps)
    st_all = [r["text"] for r in _load_jsonl(REAL_ZH / "stories.jsonl")]
    st_tr = _collect_budget(st_all, int(60_000 * scale), banned_fps, seen_fps, rng=rng, shuffle=True)

    # 4. Simple clean sentences (strictly disjoint from sm_test=sm_all[:1500] and dev)
    sm_all = [r["text"] for r in _load_jsonl(REAL_ZH / "simple.jsonl")][1500:]
    sm_clean = [t for t in sm_all if not any(c in _TRAD_MARKERS for c in t) and len(t) >= 8]
    sm_tr = _collect_budget(sm_clean, int(550_000 * scale), banned_fps, seen_fps, rng=rng, shuffle=True)

    # 5. Tianji full etiquette/workplace/communication guides + JSONs (~2.5M chars)
    tj_tr = _load_tianji_full_train(banned_fps, seen_fps, int(2_500_000 * scale), rng)

    # 6. QJD clean everyday/knowledge Chinese QA (~2.6M chars)
    qjd_tr = _load_qjd_clean(banned_fps, seen_fps, int(2_600_000 * scale), rng)

    # 7. Muice clean dialogue (~260k chars)
    mu_tr = _load_muice_clean(banned_fps, seen_fps, int(260_000 * scale), rng)

    # 8. Modern vernacular Chinese novels (~2.7M chars)
    nov_tr = _load_modern_novels_clean(banned_fps, seen_fps, int(2_700_000 * scale), rng)

    # 9. DSR1 clean everyday Chinese QA/stories (coig/neo + xhs ONLY; 0 zhihu!) (~2.0M chars)
    ds_tr = _load_dsr1_clean_qa(banned_fps, seen_fps, int(2_000_000 * scale), rng)

    # Explicit zero-leakage assertion against all 6 blind test splits
    train_texts = cw_tr + c3_tr + st_tr + sm_tr + tj_tr + qjd_tr + mu_tr + nov_tr + ds_tr
    tr_fps = {_fingerprint(t) for t in train_texts}
    for key, _, tlist in test_topics:
        overlap = sum(1 for t in tlist if _fingerprint(t) in tr_fps)
        assert overlap == 0, f"Leakage detected on test split {key}: {overlap} overlapping docs!"

    mix_stats = {
        "crosswoz": {"docs": len(cw_tr), "chars": sum(len(t) for t in cw_tr)},
        "c3": {"docs": len(c3_tr), "chars": sum(len(t) for t in c3_tr)},
        "stories_orig": {"docs": len(st_tr), "chars": sum(len(t) for t in st_tr)},
        "simple": {"docs": len(sm_tr), "chars": sum(len(t) for t in sm_tr)},
        "tianji_full": {"docs": len(tj_tr), "chars": sum(len(t) for t in tj_tr)},
        "qjd_qa": {"docs": len(qjd_tr), "chars": sum(len(t) for t in qjd_tr)},
        "muice": {"docs": len(mu_tr), "chars": sum(len(t) for t in mu_tr)},
        "modern_novels": {"docs": len(nov_tr), "chars": sum(len(t) for t in nov_tr)},
        "dsr1_clean_qa": {"docs": len(ds_tr), "chars": sum(len(t) for t in ds_tr)},
    }
    return {
        "train": train_texts,
        "dev_tr": dev_tr_texts,
        "dev_es": dev_es_texts,
        "test_topics": test_topics,
        "mix_stats": mix_stats,
    }


def _eval_docs_probs_subset(
    docs_new: Sequence[np.ndarray],
    probs_new: Sequence[np.ndarray],
    docs_ref2560: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Evaluate new model strictly on the exact positions covered by the legacy V=2,560 vocab (apples-to-apples!)."""
    nll_sum = 0.0
    hits = 0
    total = 0
    for a_new, p_new, a_ref in zip(docs_new, probs_new, docs_ref2560):
        T = min(len(a_new), len(a_ref))
        if T < 2:
            continue
        tgt_new = a_new[1:T]
        tgt_ref = a_ref[1:T]
        mask = (tgt_new > 0) & (tgt_ref > 0)
        if not np.any(mask):
            continue
        idx = np.flatnonzero(mask)
        y = tgt_new[idx]
        pr = p_new[idx]
        p_y = np.maximum(pr[np.arange(len(idx)), y].astype(np.float64), 1e-12)
        nll_sum += float(-np.sum(np.log(p_y)))
        hits += int(np.sum(np.argmax(pr, axis=-1) == y))
        total += len(idx)
    nll = nll_sum / max(total, 1)
    return {"nll": round(nll, 5), "ppl": round(float(math.exp(min(nll, 20.0))), 2), "top1": round(hits / max(total, 1), 4), "tokens": total}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast ~5-10s end-to-end smoke test")
    ap.add_argument("--epochs", type=int, default=5, help="Number of full GPU training epochs")
    ap.add_argument("--vocab-size", type=int, default=3840, help="Target clean vocab size")
    ap.add_argument("--dropout", type=float, default=0.10, help="Residual/FFN dropout rate")
    ap.add_argument("--lr", type=float, default=0.0009, help="Peak learning rate")
    ap.add_argument("--ff-mult", type=int, default=1, help="FFN hidden width multiplier (e.g. 4 for 4x FFN)")
    ap.add_argument("--ff-act", type=str, default="tanh", choices=("tanh", "silu"), help="FFN activation")
    ap.add_argument("--out-tag", type=str, default="", help="Optional suffix tag for output model/json filenames")
    ap.add_argument("--eval-only", type=str, default="", help="Load saved .pkl checkpoint and re-run Stage 2-4 eval only")
    args = ap.parse_args()

    out_bundle = OUT_BUNDLE if not args.out_tag else ROOT / "results" / "structured_text" / f"deep_tree_d256_{args.out_tag}_model.pkl"
    out_json = OUT_JSON if not args.out_tag else ROOT / "results" / "structured_text" / f"deep_tree_d256_{args.out_tag}_probe.json"

    t_all = time.perf_counter()
    print(f"=== Building Clean Zero-Leakage Chinese Corpus (smoke={args.smoke}) ===", flush=True)
    t_corp = time.perf_counter()
    data = build_13m_zero_leakage_corpus(smoke=args.smoke)
    train_texts: List[str] = data["train"]
    dev_tr_texts: List[str] = data["dev_tr"]
    dev_es_texts: List[str] = data["dev_es"]
    test_topics = data["test_topics"]
    mix_stats = data["mix_stats"]

    tot_chars = sum(len(t) for t in train_texts)
    print(f"Built {len(train_texts):,} unique train docs ({tot_chars:,} chars) in {time.perf_counter() - t_corp:.1f}s (ZERO test/dev overlap!)", flush=True)
    for k, st in mix_stats.items():
        pct = 100.0 * st["chars"] / max(tot_chars, 1)
        print(f"  - {k:15s}: {st['docs']:6,d} docs | {st['chars']:10,d} chars ({pct:4.1f}%)", flush=True)

    # Build clean vocab strictly from training corpus!
    counts = Counter(c for t in train_texts for c in t)
    tot_tr = sum(counts.values())
    tr_entropy = -sum((v / tot_tr) * math.log2(v / tot_tr) for v in counts.values())
    v_cap = 1500 if args.smoke else int(args.vocab_size)
    min_cnt = 2 if args.smoke else 10
    vocab = ["<UNK>"] + [ch for ch, cnt in counts.most_common(v_cap - 1) if cnt >= min_cnt]
    stoi = {ch: i for i, ch in enumerate(vocab)}

    # Reference V=2560 vocab for strictly apples-to-apples shared-position evaluation
    ref_stoi = None
    if REF_2560_BUNDLE.is_file():
        with REF_2560_BUNDLE.open("rb") as f:
            ref_vocab = pickle.load(f)["vocab"]
        ref_stoi = {ch: i for i, ch in enumerate(ref_vocab)}

    if args.eval_only:
        ckpt_p = Path(args.eval_only)
        with ckpt_p.open("rb") as f:
            ck = pickle.load(f)
        vocab = ck["vocab"]
        model = ck["model"]
        stoi = {ch: i for i, ch in enumerate(vocab)}
        tr_docs = _encode_texts(train_texts, stoi)
        disc_tr = _encode_texts(dev_tr_texts, stoi)
        disc_dev = _encode_texts(dev_es_texts, stoi)
        tr_cov = sum(int(np.count_nonzero(a[1:])) for a in tr_docs) / max(sum(len(a) - 1 for a in tr_docs), 1)
        n_params = _tree_param_count(model)
        cfg = model.config
        n_epochs = len(ck.get("ep_metrics", []))
        lr_max = float(args.lr)
        ep_metrics = ck.get("ep_metrics", [])
        loss_hist = ck.get("loss_hist", [])
        best_dev_nll = min((m["dev_nll"] for m in ep_metrics), default=0.0)
        train_only_sec = sum(m["train_sec"] for m in ep_metrics)
        print(f"Loaded checkpoint {ckpt_p} ({n_params:,} params, V={len(vocab)}) for Stage 2-4 re-evaluation", flush=True)
    else:
        tr_docs = _encode_texts(train_texts, stoi)
        disc_tr = _encode_texts(dev_tr_texts, stoi)
        disc_dev = _encode_texts(dev_es_texts, stoi)
        tr_cov = sum(int(np.count_nonzero(a[1:])) for a in tr_docs) / max(sum(len(a) - 1 for a in tr_docs), 1)
        print(f"Vocab size={len(vocab):,} (train cov={tr_cov:.3%}, H={tr_entropy:.2f} bits)", flush=True)

        boundary_ids = tuple(stoi[ch] for ch in ("\n", "。", "！", "？") if ch in stoi)
        n_epochs = 2 if args.smoke else int(args.epochs)
        cfg = MemoryTreeQKVConfig(
            dim=256,
            num_heads=8,
            num_hops=4,
            max_segment_len=28,
            boundary_ids=boundary_ids,
            chunk_size=28,
            passage_mode="structured",
            enable_prev_link=True,
            enable_local_attn=True,
            include_prev_leaves=True,
            deep_local_layers=True,
            symmetric_qk=False,
            shared_tree_kv=False,
            enable_pointer=False,
            max_prior_passages=24,
            section_size=6,
            section_prior=0.5,
            dtype="float32",
            lr=float(args.lr),
            weight_decay=0.002,
            grad_clip=5.0,
            dropout=float(args.dropout),
            ff_mult=int(args.ff_mult),
            ff_act=str(args.ff_act),
            seed=23,
        )
        model = MemoryTreeQKV(vocab_size=len(vocab), config=cfg)
        n_params = _tree_param_count(model)
        print(
            f"\n=== Stage 1: GPU Training Regularized dim=256 DeepTree (ff={cfg.ff_mult}x {cfg.ff_act}) ===\n"
            f"  Params: {n_params:,} ({n_params * 4 / 1e6:.2f} MB weights) | tok/param={tot_chars / n_params:.2f}x\n"
            f"  Config: dropout={cfg.dropout}, wd={cfg.weight_decay}, global_grad_clip={cfg.grad_clip}, "
            f"ff_mult={cfg.ff_mult}, ff_act={cfg.ff_act}, peak_lr={cfg.lr}, epochs={n_epochs}, max_tok=2560, dps<=64",
            flush=True,
        )

        # Step-level warmup in epoch 1, smooth epoch-to-epoch cosine schedule across epochs
        lr_max = float(args.lr)
        lr_min = 0.00010
        ep_metrics = []
        loss_hist: List[float] = []
        best_dev_nll = float("inf")
        best_params = None

        for ep in range(1, n_epochs + 1):
            t_ep = time.perf_counter()
            if ep == 1:
                wu = 10 if args.smoke else 150
                lr_val = lr_max
                cos_in_ep = False
            else:
                wu = 0
                frac = (ep - 1) / float(max(n_epochs - 1, 1))
                lr_val = lr_min + (lr_max - lr_min) * 0.5 * (1.0 + np.cos(np.pi * frac))
                cos_in_ep = False
            model.config = replace(model.config, lr=float(lr_val))
            ep_l = model.fit_documents(
                tr_docs,
                epochs=1,
                docs_per_step=64,
                max_tokens_per_step=2560,
                seed=23 + ep * 97,
                cosine_lr=cos_in_ep,
                warmup_steps=wu,
                use_gpu=True,
                log_every=0 if args.smoke else 1000,
            )
            t_train = time.perf_counter() - t_ep
            dev_p = _tree_eval_probs(model, disc_dev)
            m_dev, _, _, _ = _eval_docs_probs(disc_dev, dev_p)
            dt_ep = time.perf_counter() - t_ep
            loss_hist.append(round(ep_l[0], 4))
            mark = ""
            if m_dev["nll"] < best_dev_nll:
                best_dev_nll = m_dev["nll"]
                best_params = {k: v.copy() for k, v in model.params.items()}
                mark = " *BEST*"
            ep_metrics.append({
                "epoch": ep,
                "lr": round(float(lr_val), 5),
                "warmup_steps": wu,
                "train_loss": round(ep_l[0], 4),
                "dev_nll": round(m_dev["nll"], 5),
                "dev_ppl": round(m_dev["ppl"], 2),
                "dev_top1": round(m_dev["top1"], 4),
                "train_sec": round(t_train, 1),
                "train_tok_per_sec": round(tot_chars / max(t_train, 1e-6), 0),
            })
            print(
                f"  ep={ep:2d}/{n_epochs} (lr={lr_val:.5f}, wu={wu:3d}) train_loss={ep_l[0]:.4f} "
                f"dev_es_nll={m_dev['nll']:.5f} dev_ppl={m_dev['ppl']:5.2f} dev_top1={m_dev['top1']:.2%} "
                f"(GPU={t_train:.1f}s @ {tot_chars / max(t_train, 1e-6):,.0f} tok/s, tot={dt_ep:.1f}s){mark}",
                flush=True,
            )
            # Incremental checkpoint save on every new best so progress is never lost
            if mark and not args.smoke:
                with out_bundle.open("wb") as f:
                    pickle.dump({"vocab": vocab, "model": model, "loss_hist": loss_hist, "ep_metrics": ep_metrics}, f, protocol=5)

        if best_params is not None:
            model.params = best_params
        train_only_sec = sum(m["train_sec"] for m in ep_metrics)
        print(
            f"GPU {n_epochs}-epoch training done: GPU train={train_only_sec:.1f}s "
            f"({tot_chars * n_epochs / max(train_only_sec, 1e-6):,.0f} tok/s avg, best dev_nll={best_dev_nll:.5f})",
            flush=True,
        )

    # ---------------- Stage 2: Fit Copy16 & Optional Entropy-Gated Context ----------------
    print("\n=== Stage 2: Fitting Copy16 & Optional Entropy-Gated Context on Dev ===", flush=True)
    dev_tr_multi = [a for a in disc_tr if len(a) >= 16]
    dev_es_multi = [a for a in disc_dev if len(a) >= 16]
    p_dtr = _tree_eval_probs(model, dev_tr_multi)
    p_des = _tree_eval_probs(model, dev_es_multi)
    copy_pure = _fit_copy_on_dev(vocab, dev_tr_multi, p_dtr, dev_es_multi, p_des)

    ctx_model = ContextFeatureModel(
        vocab,
        ContextFeatureConfig(
            orders=(2, 3, 4),
            boundary_ids=tuple(stoi[ch] for ch in ("\n", "。") if ch in stoi),
        ),
    )
    # Fit lightweight n-gram stats on a strictly SHUFFLED balanced subset across ALL 9 domains (fixes domain-order skew!)
    ctx_cap = 250_000 if args.smoke else 2_500_000
    ctx_rng = np.random.default_rng(101)
    ctx_order = ctx_rng.permutation(len(tr_docs))
    ctx_tot = 0
    for idx_c in ctx_order:
        a = tr_docs[int(idx_c)]
        ctx_model.fit(a)
        ctx_tot += len(a)
        if ctx_tot >= ctx_cap:
            break

    dev_all_p = _tree_eval_probs(model, disc_dev)
    dev_all_ctx = [ctx_model.probabilities(a) for a in disc_dev]
    best_cw, best_es, best_nll = 0.0, 0.0, float("inf")
    for cw in (0.0, 0.15, 0.25):
        for es in (0.0, 2.5, 3.5):
            if cw == 0.0 and es > 0.0:
                continue
            blended = _blend_context(dev_all_p, dev_all_ctx, cw, es)
            m, _, _, _ = _eval_docs_probs(disc_dev, blended)
            if m["nll"] < best_nll:
                best_nll, best_cw, best_es = m["nll"], cw, es
    print(
        f"Copy16 rules={[r.rule_id for r in copy_pure.active_rules]} | "
        f"Best gated ctx: cw={best_cw:.2f}, es={best_es:.1f} (dev NLL={best_nll:.5f})",
        flush=True,
    )

    dtr_ctx = [ctx_model.probabilities(a) for a in dev_tr_multi]
    des_ctx = [ctx_model.probabilities(a) for a in dev_es_multi]
    copy_full = _fit_copy_on_dev(
        vocab,
        dev_tr_multi, _blend_context(p_dtr, dtr_ctx, best_cw, best_es),
        dev_es_multi, _blend_context(p_des, des_ctx, best_cw, best_es),
    )

    if not args.smoke:
        with out_bundle.open("wb") as f:
            pickle.dump(
                {"vocab": vocab, "model": model, "copy_head": copy_pure, "loss_hist": loss_hist, "ep_metrics": ep_metrics},
                f, protocol=5,
            )
        print(f"Saved regularized dim=256 DeepTree bundle to {out_bundle} ({out_bundle.stat().st_size / 1e6:.1f} MB)", flush=True)

    # ---------------- Stage 3: Full 6-Topic Blind Evaluation ----------------
    print("\n=== Stage 3: 6-Topic Blind Evaluation (New vs 1x-tanh 13M vs d128_9ep vs Old 9M RC-v2) ===", flush=True)
    v2_topics = json.loads(PREV_V2_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_V2_JSON.is_file() else {}
    ep9_topics = json.loads(PREV_9EP_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_9EP_JSON.is_file() else {}
    d256_old_topics = json.loads(PREV_D256_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_D256_JSON.is_file() else {}
    d256_13m_topics = json.loads(PREV_D256_13M_JSON.read_text(encoding="utf-8")).get("topics", {}) if PREV_D256_13M_JSON.is_file() else {}

    topic_results: Dict[str, dict] = {}
    for key, desc, texts in test_topics:
        docs = [np.array([stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
        cov = sum(int(np.count_nonzero(a[1:])) for a in docs) / max(sum(len(a) - 1 for a in docs), 1)
        p_tr = _tree_eval_probs(model, docs)
        p_cp = [copy_pure.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, p_tr)]
        ctx_p = [ctx_model.probabilities(a) for a in docs]
        p_full = [copy_full.apply_stream_probs(a, p).astype(np.float64) for a, p in zip(docs, _blend_context(p_tr, ctx_p, best_cw, best_es))]

        m_tr, _, _, _ = _eval_docs_probs(docs, p_tr)
        m_cp, _, _, _ = _eval_docs_probs(docs, p_cp)
        m_fl, _, _, _ = _eval_docs_probs(docs, p_full)

        m_shared = None
        if ref_stoi is not None:
            docs_ref = [np.array([ref_stoi.get(c, 0) for c in t], dtype=np.int32) for t in texts if len(t) >= 3]
            m_shared = _eval_docs_probs_subset(docs, p_tr, docs_ref)

        ep9_tr = ep9_topics.get(key, {}).get("deep_tree_9ep", {}).get("ppl")
        ep9_fl = ep9_topics.get(key, {}).get("deep_tree_9ep_full", {}).get("ppl")
        d256_old_tr = d256_old_topics.get(key, {}).get("d256_pure", {}).get("ppl")
        d256_13m_tr = d256_13m_topics.get(key, {}).get("d256_13m_pure", {}).get("ppl")
        v2_fl = v2_topics.get(key, {}).get("full_stack", {}).get("ppl")

        topic_results[key] = {
            "desc": desc,
            "vocab_cov": round(cov, 4),
            "d256_13m_pure": m_tr,
            "d256_13m_pure_on_v2560_pos": m_shared,
            "d256_13m_copy16": m_cp,
            "d256_13m_full": m_fl,
            "d256_13m_1xtanh_pure_ppl": d256_13m_tr,
            "d256_1p68m_pure_ppl": d256_old_tr,
            "d128_9ep_pure_ppl": ep9_tr,
            "d128_9ep_full_ppl": ep9_fl,
            "v2_full_ppl": v2_fl,
        }
        sh_s = f" (on V2560={m_shared['ppl']:6.2f})" if m_shared is not None else ""
        t1x_s = f" | 1xTanh13M={d256_13m_tr:6.2f}" if d256_13m_tr is not None else ""
        ref_s = f"{t1x_s} | d128_9ep={ep9_tr:6.2f}/{ep9_fl:6.2f} | Old9M={v2_fl:6.2f}" if (ep9_tr and v2_fl) else t1x_s
        print(
            f"  [{key:17s}] cov={cov:5.1%} | pure={m_tr['ppl']:6.2f}({m_tr['top1']:5.2%}){sh_s} | "
            f"+Copy16={m_cp['ppl']:6.2f}({m_cp['top1']:5.2%}) | +Full={m_fl['ppl']:6.2f}{ref_s}",
            flush=True,
        )

    # ---------------- Stage 4: Live Unedited 64-Char Continuations ----------------
    print("\n=== Stage 4: Live Unedited 64-Char Continuations (d256_13M DeepTree + Bigram Guard) ===", flush=True)
    live_prompts = [
        ("旅游订店（CrossWOZ）", "你好，麻烦帮我推荐一个门票免费、评分4.5分以上的景点。\n"),
        ("日常买菜砍价（C3）", "香蕉四块五一斤太贵了，便宜点儿!早市上才卖三块八。\n"),
        ("职场工作聊天（C3）", "听说你们公司要派你去南方工作?\n"),
        ("小学短故事（Stories）", "从前有一只小猫，它非常喜欢去河边钓鱼。有一天早晨，小猫提着桶来到河边，"),
        ("人情礼仪问答（Tianji）", "饭局上给领导敬酒时怎么说？\n"),
        ("科技评测长文（未见OOD）", "回到一开始的对比视频，这款新车的隔音和底盘表现都很不错，"),
        ("生活常识问答（泛化）", "春天容易犯困是什么原因？\n"),
        ("现代叙事续写（泛化）", "天色渐渐暗了下来，街角的小面馆亮起了温暖的灯光，老陈推开门走了进去，"),
    ]
    gen_len = 24 if args.smoke else 64
    conts = []
    for idx, (label, pr) in enumerate(live_prompts):
        pr_ids = [stoi.get(c, 0) for c in pr]
        g_pure = "".join(vocab[t] for t in _generate_guarded(model, None, pr_ids, length=gen_len, bigram_penalty=3.0, seed=11 + idx))
        g_cp = "".join(vocab[t] for t in _generate_guarded(model, copy_pure, pr_ids, length=gen_len, bigram_penalty=3.0, seed=11 + idx))
        conts.append({"topic": label, "prompt": pr, "deep_tree_pure": g_pure, "deep_tree_copy16_guarded": g_cp})
        print(f"  [{label}] {pr!r}", flush=True)
        print(f"    Pure   : {g_pure!r}", flush=True)
        print(f"    +Copy16: {g_cp!r}", flush=True)

    if not args.smoke:
        out = {
            "model_bundle_path": str(out_bundle),
            "model_bundle_mb": round(out_bundle.stat().st_size / 1e6, 2),
            "params": n_params,
            "vocab_size": len(vocab),
            "train_docs": len(tr_docs),
            "train_chars": tot_chars,
            "train_cov": round(tr_cov, 4),
            "train_entropy_bits": round(tr_entropy, 3),
            "mix_stats": mix_stats,
            "config": {
                "dim": cfg.dim, "num_heads": cfg.num_heads, "num_hops": cfg.num_hops,
                "ff_mult": cfg.ff_mult, "ff_act": cfg.ff_act,
                "dropout": cfg.dropout, "weight_decay": cfg.weight_decay,
                "grad_clip": cfg.grad_clip, "peak_lr": lr_max, "epochs": n_epochs,
            },
            "gpu_train_sec": round(train_only_sec, 1),
            "gpu_train_tok_per_sec": round(tot_chars * n_epochs / max(train_only_sec, 1e-6), 1),
            "ep_metrics": ep_metrics,
            "loss_hist": loss_hist,
            "best_dev_nll": round(best_dev_nll, 5),
            "best_gated_ctx": {"cw": best_cw, "ent_scale": best_es},
            "topics": topic_results,
            "live_continuations": conts,
            "elapsed_sec": round(time.perf_counter() - t_all, 1),
        }
        out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved {out_json} (total {out['elapsed_sec']}s)", flush=True)
    else:
        print(f"\nSmoke test PASSED cleanly in {time.perf_counter() - t_all:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
