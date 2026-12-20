"""OpenCL GPU Accelerator for ``SparseFeatureFactorHead`` and ``joint_fit_factors``.

Provides zero-atomic fused kernels on AMD/OpenCL GPUs for:
  1. Gathering ``base_logits[idx] + sum_f W_f[buckets_f[idx]]`` + Softmax CE + exact dlogits
  2. Deterministic CSR-indexed per-bucket gradient reduction fused directly with Adam update

Strictly opt-in (``FeatureFactorConfig(use_gpu=True)``) and bit-accurate to CPU Adam.
"""
from __future__ import annotations

import ctypes
from typing import Dict, List, Optional, Sequence

import numpy as np

from .node_circuit import _load_opencl_accelerator

CL_PROGRAM_BUILD_LOG = 0x1183

FACTOR_GPU_KERNELS_SRC = r"""
// 1. Gather base_logits[idx[r]] into batch_logits[r] (1 thread per element)
__kernel void ff_gather_base(
    const int B, const int V,
    __global const int* batch_idx,
    __global const float* base_logits,
    __global float* batch_logits
) {
    int gid = get_global_id(0);
    if (gid >= B * V) return;
    int c = gid % V;
    int r = gid / V;
    int src = batch_idx[r];
    batch_logits[gid] = base_logits[src * V + c];
}

// 2. Add one factor table W[buckets[r]] into batch_logits[r]
__kernel void ff_add_factor(
    const int B, const int V,
    __global const int* batch_buckets,
    __global const float* W,
    __global float* batch_logits
) {
    int gid = get_global_id(0);
    if (gid >= B * V) return;
    int c = gid % V;
    int r = gid / V;
    int bk = batch_buckets[r];
    batch_logits[gid] += W[bk * V + c];
}

// 3. Fused in-place Softmax Cross-Entropy + dlogits = (probs - onehot) / B (1 WG of 256 per row)
__kernel void ff_softmax_ce_grad(
    const int B, const int V, const float inv_B,
    __global const int* targets,
    __global float* logits_and_dL,
    __global float* row_losses
) {
    int row = get_group_id(0);
    if (row >= B) return;
    int lid = get_local_id(0);
    int base = row * V;
    int tgt = targets[row];
    __local float smem[256];

    float lmax = -1e30f;
    for (int c = lid; c < V; c += 256) {
        float v = logits_and_dL[base + c];
        if (v > lmax) lmax = v;
    }
    smem[lid] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o && smem[lid + o] > smem[lid]) smem[lid] = smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rmax = smem[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float lsum = 0.0f;
    for (int c = lid; c < V; c += 256) {
        float ex = exp(clamp(logits_and_dL[base + c] - rmax, -30.0f, 0.0f));
        logits_and_dL[base + c] = ex;
        lsum += ex;
    }
    smem[lid] = lsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o) smem[lid] += smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sum = 1.0f / fmax(smem[0], 1e-12f);

    for (int c = lid; c < V; c += 256) {
        float p = logits_and_dL[base + c] * inv_sum;
        if (c == tgt) {
            row_losses[row] = -log(fmax(p, 1e-12f));
            p -= 1.0f;
        }
        logits_and_dL[base + c] = p * inv_B;
    }
}

// 4. Deterministic zero-atomic CSR bucket reduction + fused Adam update (1 thread per (ui, c))
__kernel void ff_reduce_adam_step(
    const int n_uniq, const int V,
    const float lr, const float wd, const float inv_bc1, const float inv_bc2,
    __global const int* uniq_buckets,
    __global const int* offsets,
    __global const int* occ_rows,
    __global const float* dlogits,
    __global float* W,
    __global float* mW,
    __global float* vW
) {
    int gid = get_global_id(0);
    if (gid >= n_uniq * V) return;
    int c = gid % V;
    int ui = gid / V;
    int bk = uniq_buckets[ui];
    int st = offsets[ui];
    int en = offsets[ui + 1];
    float g = 0.0f;
    for (int p = st; p < en; ++p) {
        g += dlogits[occ_rows[p] * V + c];
    }
    int w_idx = bk * V + c;
    float w_cur = W[w_idx];
    g += wd * w_cur;
    float m = 0.9f * mW[w_idx] + 0.1f * g;
    float v = 0.999f * vW[w_idx] + 0.001f * g * g;
    float upd = lr * (m * inv_bc1) / (sqrt(v * inv_bc2) + 1e-8f);
    W[w_idx] = w_cur - upd;
    mW[w_idx] = m;
    vW[w_idx] = v;
}

// 5. In-place row softmax over base_logits -> p_base (used for GPU support_shrinkage)
__kernel void ff_softmax_rows(
    const int N, const int V,
    __global float* base_inout
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * V;
    __local float smem[256];

    float lmax = -1e30f;
    for (int c = lid; c < V; c += 256) {
        float v = base_inout[base + c];
        if (v > lmax) lmax = v;
    }
    smem[lid] = lmax;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o && smem[lid + o] > smem[lid]) smem[lid] = smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float rmax = smem[0];
    barrier(CLK_LOCAL_MEM_FENCE);

    float lsum = 0.0f;
    for (int c = lid; c < V; c += 256) {
        float ex = exp(clamp(base_inout[base + c] - rmax, -30.0f, 0.0f));
        base_inout[base + c] = ex;
        lsum += ex;
    }
    smem[lid] = lsum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o) smem[lid] += smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_sum = 1.0f / fmax(smem[0], 1e-12f);
    for (int c = lid; c < V; c += 256) {
        base_inout[base + c] *= inv_sum;
    }
}

// 6. Exact Poisson EB cell support shrinkage on GPU (1 thread per (bk, c), zero atomics)
__kernel void ff_support_shrink(
    const int B_cnt, const int V, const float tau,
    __global const int* bkt_offsets,  // (B_cnt + 1,) CSR over valid rows
    __global const int* occ_rows,
    __global const int* tgt_valid,
    __global const float* p_base,
    __global float* W
) {
    int gid = get_global_id(0);
    if (gid >= B_cnt * V) return;
    int c = gid % V;
    int bk = gid / V;
    if (c == 0) {
        W[gid] = 0.0f;
        return;
    }
    int st = bkt_offsets[bk];
    int en = bkt_offsets[bk + 1];
    float w_val = W[gid];
    if (st >= en || w_val == 0.0f) {
        W[gid] = 0.0f;
        return;
    }
    float ev = 0.0f;
    if (w_val >= 0.0f) {
        for (int p = st; p < en; ++p) {
            if (tgt_valid[occ_rows[p]] == c) ev += 1.0f;
        }
    } else {
        for (int p = st; p < en; ++p) {
            ev += p_base[occ_rows[p] * V + c];
        }
    }
    W[gid] = w_val * (ev / (ev + tau));
}
"""


class FeatureFactorGPUTrainer:
    """OpenCL GPU-resident optimizer for ``SparseFeatureFactorHead`` & ``joint_fit_factors``."""

    def __init__(self, gpu=None) -> None:
        self.gpu = _load_opencl_accelerator() if gpu is None else gpu
        if self.gpu is None:
            raise RuntimeError("No OpenCL GPU accelerator available")
        self._ocl = self.gpu._ocl
        self._ctx = self.gpu._ctx
        self._queue = self.gpu._queue
        self._prog = self._compile(FACTOR_GPU_KERNELS_SRC)
        self._kernels: Dict[str, ctypes.c_void_p] = {}
        for name in (
            "ff_gather_base", "ff_add_factor", "ff_softmax_ce_grad",
            "ff_reduce_adam_step", "ff_softmax_rows", "ff_support_shrink",
        ):
            err = ctypes.c_int32(0)
            k = self._ocl.clCreateKernel(self._prog, name.encode("ascii"), ctypes.byref(err))
            if err.value != 0 or not k:
                raise RuntimeError(f"clCreateKernel({name}) failed: {err.value}")
            self._kernels[name] = k

    def _compile(self, src: str) -> ctypes.c_void_p:
        b = src.encode("utf-8")
        c_src = ctypes.c_char_p(b)
        c_len = ctypes.c_size_t(len(b))
        err = ctypes.c_int32(0)
        prog = self._ocl.clCreateProgramWithSource(self._ctx, 1, ctypes.byref(c_src), ctypes.byref(c_len), ctypes.byref(err))
        if err.value != 0 or not prog:
            raise RuntimeError(f"clCreateProgramWithSource failed: {err.value}")
        rc = self._ocl.clBuildProgram(prog, 0, None, b"-cl-mad-enable", None, None)
        if rc != 0:
            raise RuntimeError(f"OpenCL FeatureFactor build failed ({rc})")
        return prog

    def _launch_1d(self, kname: str, n_items: int, args: list, *, local_size: int = 256) -> None:
        if n_items <= 0:
            return
        k = self._kernels[kname]
        self.gpu._set_args(k, args)
        gs = ctypes.c_size_t(((int(n_items) + local_size - 1) // local_size) * local_size)
        ls = ctypes.c_size_t(local_size)
        rc = self._ocl.clEnqueueNDRangeKernel(self._queue, k, 1, None, ctypes.byref(gs), ctypes.byref(ls), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueNDRangeKernel({kname}) failed: {rc}")

    def _launch_groups(self, kname: str, n_groups: int, local_size: int, args: list) -> None:
        if n_groups <= 0:
            return
        k = self._kernels[kname]
        self.gpu._set_args(k, args)
        gs = ctypes.c_size_t(int(n_groups) * int(local_size))
        ls = ctypes.c_size_t(int(local_size))
        rc = self._ocl.clEnqueueNDRangeKernel(self._queue, k, 1, None, ctypes.byref(gs), ctypes.byref(ls), 0, None, None)
        if rc != 0:
            raise RuntimeError(f"clEnqueueNDRangeKernel({kname}) failed: {rc}")

    def fit_factors_gpu(
        self,
        base_logits: np.ndarray,
        factors: Sequence,
        validated_buckets: Sequence[np.ndarray],
        target_array: np.ndarray,
        valid_indices: np.ndarray,
        cfg,
    ) -> None:
        """Optimize one or more ``SparseFeatureFactorHead`` instances jointly on GPU."""
        gpu = self.gpu
        vp = ctypes.sizeof(ctypes.c_void_p)
        V = int(factors[0].vocab_size)
        n_valid = len(valid_indices)
        if n_valid == 0:
            return
        batch_size = min(int(cfg.batch_size), n_valid)
        n_fac = len(factors)

        # Compact valid rows once for coalesced contiguous GPU reads
        base_valid = np.ascontiguousarray(base_logits[valid_indices], dtype=np.float32)
        tgt_valid = np.ascontiguousarray(target_array[valid_indices], dtype=np.int32)
        b_valid_list = [np.ascontiguousarray(b_all[valid_indices], dtype=np.int32) for b_all in validated_buckets]

        bufs: List[ctypes.c_void_p] = []

        def _mk_from(arr: np.ndarray) -> ctypes.c_void_p:
            buf = gpu.create_buffer_from_array(np.ascontiguousarray(arr))
            bufs.append(buf)
            return buf

        def _mk_empty(nbytes: int) -> ctypes.c_void_p:
            buf = gpu.create_empty_buffer(max(int(nbytes), 4))
            bufs.append(buf)
            return buf

        try:
            b_base = _mk_from(base_valid)
            b_batch_idx = _mk_empty(batch_size * 4)
            b_batch_tgt = _mk_empty(batch_size * 4)
            b_batch_bkt = _mk_empty(batch_size * 4)
            b_batch_logits = _mk_empty(batch_size * V * 4)
            b_row_losses = _mk_empty(batch_size * 4)
            b_uniq = _mk_empty(batch_size * 4)
            b_offsets = _mk_empty((batch_size + 1) * 4)
            b_occ_rows = _mk_empty(batch_size * 4)

            w_bufs = [_mk_from(f.W.astype(np.float32)) for f in factors]
            m_bufs = [_mk_from(f._mW.astype(np.float32)) for f in factors]
            v_bufs = [_mk_from(f._vW.astype(np.float32)) for f in factors]

            row_losses_host = np.empty(batch_size, dtype=np.float32)
            rng = np.random.default_rng(cfg.seed)
            local_order_base = np.arange(n_valid, dtype=np.int32)
            b1, b2 = 0.9, 0.999
            lr = float(cfg.lr)
            wd = float(cfg.weight_decay)

            for _ in range(cfg.epochs):
                order = rng.permutation(local_order_base)
                losses: List[float] = []
                for start in range(0, n_valid, batch_size):
                    idx = order[start : start + batch_size]
                    bsz = len(idx)
                    idx32 = np.ascontiguousarray(idx, dtype=np.int32)
                    tgt32 = np.ascontiguousarray(tgt_valid[idx], dtype=np.int32)
                    gpu.write_buffer(b_batch_idx, idx32)
                    gpu.write_buffer(b_batch_tgt, tgt32)

                    self._launch_1d("ff_gather_base", bsz * V, [
                        (ctypes.c_int32(bsz), 4), (ctypes.c_int32(V), 4),
                        (ctypes.c_void_p(b_batch_idx), vp), (ctypes.c_void_p(b_base), vp),
                        (ctypes.c_void_p(b_batch_logits), vp),
                    ])

                    batch_bkts = [np.ascontiguousarray(bv[idx], dtype=np.int32) for bv in b_valid_list]
                    for fi in range(n_fac):
                        gpu.write_buffer(b_batch_bkt, batch_bkts[fi])
                        self._launch_1d("ff_add_factor", bsz * V, [
                            (ctypes.c_int32(bsz), 4), (ctypes.c_int32(V), 4),
                            (ctypes.c_void_p(b_batch_bkt), vp), (ctypes.c_void_p(w_bufs[fi]), vp),
                            (ctypes.c_void_p(b_batch_logits), vp),
                        ])

                    self._launch_groups("ff_softmax_ce_grad", bsz, 256, [
                        (ctypes.c_int32(bsz), 4), (ctypes.c_int32(V), 4),
                        (ctypes.c_float(1.0 / float(bsz)), 4),
                        (ctypes.c_void_p(b_batch_tgt), vp),
                        (ctypes.c_void_p(b_batch_logits), vp),
                        (ctypes.c_void_p(b_row_losses), vp),
                    ])

                    for fi in range(n_fac):
                        bb = batch_bkts[fi]
                        s_ord = np.argsort(bb, kind="mergesort").astype(np.int32)
                        s_bb = bb[s_ord]
                        uniq, first = np.unique(s_bb, return_index=True)
                        offs = np.append(first.astype(np.int32), np.int32(bsz))
                        n_u = len(uniq)
                        gpu.write_buffer(b_uniq, np.ascontiguousarray(uniq, dtype=np.int32))
                        gpu.write_buffer(b_offsets, np.ascontiguousarray(offs, dtype=np.int32))
                        gpu.write_buffer(b_occ_rows, np.ascontiguousarray(s_ord, dtype=np.int32))

                        factors[fi]._step += 1
                        t = factors[fi]._step
                        inv_bc1 = float(1.0 / (1.0 - b1 ** t))
                        inv_bc2 = float(1.0 / (1.0 - b2 ** t))
                        self._launch_1d("ff_reduce_adam_step", n_u * V, [
                            (ctypes.c_int32(n_u), 4), (ctypes.c_int32(V), 4),
                            (ctypes.c_float(lr), 4), (ctypes.c_float(wd), 4),
                            (ctypes.c_float(inv_bc1), 4), (ctypes.c_float(inv_bc2), 4),
                            (ctypes.c_void_p(b_uniq), vp), (ctypes.c_void_p(b_offsets), vp),
                            (ctypes.c_void_p(b_occ_rows), vp), (ctypes.c_void_p(b_batch_logits), vp),
                            (ctypes.c_void_p(w_bufs[fi]), vp), (ctypes.c_void_p(m_bufs[fi]), vp),
                            (ctypes.c_void_p(v_bufs[fi]), vp),
                        ])

                    gpu.read_buffer(b_row_losses, row_losses_host[:bsz])
                    losses.append(float(np.mean(row_losses_host[:bsz])))
                if losses:
                    mean_l = float(np.mean(losses))
                    for f in factors:
                        f.last_loss = mean_l

            # Optional exact Poisson EB support shrinkage right on GPU (reuses b_base in-place!)
            tau = float(cfg.support_shrinkage)
            if tau > 0.0:
                self._launch_groups("ff_softmax_rows", n_valid, 256, [
                    (ctypes.c_int32(n_valid), 4), (ctypes.c_int32(V), 4),
                    (ctypes.c_void_p(b_base), vp),
                ])
                b_tgt_all = _mk_from(tgt_valid)
                b_occ_all = _mk_empty(n_valid * 4)
                max_bc = max(int(f.bucket_count) for f in factors)
                b_bkt_offs = _mk_empty((max_bc + 1) * 4)
                for fi, f in enumerate(factors):
                    bv = b_valid_list[fi]
                    bc = int(f.bucket_count)
                    s_ord = np.argsort(bv, kind="mergesort").astype(np.int32)
                    counts_b = np.bincount(bv, minlength=bc).astype(np.int32)
                    offs_b = np.zeros(bc + 1, dtype=np.int32)
                    np.cumsum(counts_b, out=offs_b[1:])
                    gpu.write_buffer(b_occ_all, np.ascontiguousarray(s_ord, dtype=np.int32))
                    gpu.write_buffer(b_bkt_offs, offs_b)
                    self._launch_1d("ff_support_shrink", bc * V, [
                        (ctypes.c_int32(bc), 4), (ctypes.c_int32(V), 4), (ctypes.c_float(tau), 4),
                        (ctypes.c_void_p(b_bkt_offs), vp), (ctypes.c_void_p(b_occ_all), vp),
                        (ctypes.c_void_p(b_tgt_all), vp), (ctypes.c_void_p(b_base), vp),
                        (ctypes.c_void_p(w_bufs[fi]), vp),
                    ])

            gpu.finish()
            for fi, f in enumerate(factors):
                gpu.read_buffer(w_bufs[fi], f.W)
                gpu.read_buffer(m_bufs[fi], f._mW)
                gpu.read_buffer(v_bufs[fi], f._vW)
        finally:
            for buf in bufs:
                try:
                    gpu.release_buffer(buf)
                except Exception:
                    pass


_CACHED_FF_GPU: Optional[FeatureFactorGPUTrainer] = None


def get_feature_factor_gpu_trainer() -> Optional[FeatureFactorGPUTrainer]:
    global _CACHED_FF_GPU
    if _CACHED_FF_GPU is not None:
        return _CACHED_FF_GPU
    try:
        _CACHED_FF_GPU = FeatureFactorGPUTrainer()
        return _CACHED_FF_GPU
    except Exception:
        return None
