"""Full GPU-Resident Batched OpenCL Trainer for ``MemoryTreeQKV`` (Zero Intermediate Syncs).

Packs arbitrary mixed-length batches of documents into contiguous flat GPU tensors
``(S_tot, L, d)`` and ``(N_tot, d)`` with strict per-document boundary isolation,
running:
  - Content-gated segment encoder (``W_ue/W_uh/W_ge/W_gh``)
  - Structured passage pooling + ``ln_c`` + optional ``prev_link``
  - Optional Level-2 ``Section`` compression (strictly causal ``g < q_sec``)
  - Multi-hop Pre-LN unified QKV + FFN (prior passages + sections + local leaves
    + optional ``include_prev_leaves`` + optional ``deep_local_layers`` + null slot)
  - Vocab output head + fused GPU Softmax Cross-Entropy + GPU-resident AdamW

Zero intermediate CPU<->GPU round-trips per step: uploads only tiny integer index
arrays (~30 KB) and reads back scalar batch loss. Syncs exact trained weights and
Adam states back to ``MemoryTreeQKV`` on completion.
"""
from __future__ import annotations

import ctypes
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .memory_tree_qkv import MemoryTreeQKV
from .node_circuit import _load_opencl_accelerator

CL_PROGRAM_BUILD_LOG = 0x1183

TREE_GPU_KERNELS_SRC = r"""
#define MAX_K 160
#define MAX_SEC 32

inline float fast_sigmoid(float x) {
    float c = clamp(x, -16.0f, 16.0f);
    return 1.0f / (1.0f + exp(-c));
}

// 1. Gather token + local position embeddings: x_emb[s, l, k] = mask ? (E[tok] + P_loc[l]) : 0
__kernel void mt_embed_fwd(
    const int S, const int L, const int d,
    __global const int* seg_toks,
    __global const int* seg_lens,
    __global const float* E,
    __global const float* P_loc,
    __global float* x_emb
) {
    int gid = get_global_id(0);
    int total = S * L * d;
    if (gid >= total) return;
    int k = gid % d;
    int sl = gid / d;
    int l = sl % L;
    int s = sl / L;
    if (l < seg_lens[s]) {
        int tok = seg_toks[sl];
        x_emb[gid] = E[tok * d + k] + P_loc[l * d + k];
    } else {
        x_emb[gid] = 0.0f;
    }
}

// Scatter-reduce d_x_emb into dP_loc (per l, k) — deterministic, zero atomics
__kernel void mt_pos_grad_reduce(
    const int S, const int L, const int d,
    __global const int* seg_lens,
    __global const float* dx_emb,
    __global float* dP_loc
) {
    int gid = get_global_id(0);
    if (gid >= L * d) return;
    int k = gid % d;
    int l = gid / d;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) {
        if (l < seg_lens[s]) {
            acc += dx_emb[(s * L + l) * d + k];
        }
    }
    dP_loc[gid] += acc;
}

// Deterministic embedding gradient gather per (tok, k) via active token list (zero atomics)
__kernel void mt_emb_grad_reduce(
    const int n_occ, const int d,
    __global const int* uniq_toks,
    __global const int* tok_offsets,
    __global const int* occ_sl,
    const int n_uniq,
    __global const float* dx_emb,
    __global float* dE
) {
    int gid = get_global_id(0);
    if (gid >= n_uniq * d) return;
    int k = gid % d;
    int ui = gid / d;
    int tok = uniq_toks[ui];
    int st = tok_offsets[ui];
    int en = tok_offsets[ui + 1];
    float acc = 0.0f;
    for (int i = st; i < en; ++i) {
        acc += dx_emb[occ_sl[i] * d + k];
    }
    dE[tok * d + k] += acc;
}

// 2. Segment gated recurrent encoder step t (1 thread per (s, k))
__kernel void mt_seg_enc_step_fwd(
    const int S, const int L, const int d, const int t,
    __global const int* seg_lens,
    __global const float* x_emb,
    __global const float* xe_u,
    __global const float* xe_g,
    __global const float* hu_t,
    __global const float* hg_t,
    __global const float* h_prev,
    __global float* h_cur,
    __global float* h_all,
    __global float* u_all,
    __global float* g_all
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    int sl_d = (s * L + t) * d + k;
    float hp = (t == 0) ? 0.0f : h_prev[gid];
    float u = tanh(xe_u[sl_d] + hu_t[gid]);
    float g = fast_sigmoid(xe_g[sl_d] + hg_t[gid]);
    u_all[sl_d] = u;
    g_all[sl_d] = g;
    if (t < seg_lens[s]) {
        float hn = (1.0f - g) * hp + g * (x_emb[sl_d] + u);
        h_cur[gid] = hn;
        h_all[sl_d] = hn;
    } else {
        h_cur[gid] = hp;
        h_all[sl_d] = 0.0f;
    }
}

__kernel void mt_seg_enc_step_bwd(
    const int S, const int L, const int d, const int t,
    __global const int* seg_lens,
    __global const float* x_emb,
    __global const float* h_all,
    __global const float* u_all,
    __global const float* g_all,
    __global const float* dh_all,
    __global const float* dh_next,
    __global float* dx_emb,
    __global float* dpre_u_t,
    __global float* dpre_g_t,
    __global float* dh_prev_direct
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    int sl_d = (s * L + t) * d + k;
    if (t < seg_lens[s]) {
        float dh_t = dh_next[gid] + dh_all[sl_d];
        float g = g_all[sl_d];
        float u = u_all[sl_d];
        float hp = (t == 0) ? 0.0f : h_all[(s * L + (t - 1)) * d + k];
        float xe = x_emb[sl_d];
        float dg = dh_t * (xe + u - hp);
        float du = dh_t * g;
        dx_emb[sl_d] = dh_t * g;
        dpre_u_t[gid] = du * (1.0f - u * u);
        dpre_g_t[gid] = dg * g * (1.0f - g);
        dh_prev_direct[gid] = dh_t * (1.0f - g);
    } else {
        dx_emb[sl_d] = 0.0f;
        dpre_u_t[gid] = 0.0f;
        dpre_g_t[gid] = 0.0f;
        dh_prev_direct[gid] = dh_next[gid];
    }
}

// 3. Passage structured salience softmax + weighted pool (1 work-group per segment)
__kernel void mt_sal_pool_fwd(
    const int S, const int L, const int d,
    __global const int* seg_lens,
    __global const float* h_all,
    __global const float* w_sal,
    __global float* sal_alpha,
    __global float* sal_pool
) {
    int s = get_group_id(0);
    if (s >= S) return;
    int lid = get_local_id(0);
    int slen = seg_lens[s];
    __local float scores[64];
    __local float smax;
    __local float ssum;
    if (lid < L) {
        if (lid < slen) {
            float acc = 0.0f;
            int base = (s * L + lid) * d;
            for (int k = 0; k < d; ++k) acc += h_all[base + k] * w_sal[k];
            scores[lid] = acc;
        } else {
            scores[lid] = -1e9f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float mx = -1e30f;
        for (int l = 0; l < slen; ++l) if (scores[l] > mx) mx = scores[l];
        smax = mx;
        float sm = 0.0f;
        for (int l = 0; l < L; ++l) {
            float e = (l < slen) ? exp(clamp(scores[l] - mx, -30.0f, 0.0f)) : 0.0f;
            scores[l] = e;
            sm += e;
        }
        ssum = fmax(sm, 1e-12f);
        for (int l = 0; l < L; ++l) {
            float a = (l < slen) ? (scores[l] / ssum) : 0.0f;
            scores[l] = a;
            sal_alpha[s * L + l] = a;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = lid; k < d; k += get_local_size(0)) {
        float acc = 0.0f;
        for (int l = 0; l < slen; ++l) acc += scores[l] * h_all[(s * L + l) * d + k];
        sal_pool[s * d + k] = acc;
    }
}

__kernel void mt_sal_pool_bwd(
    const int S, const int L, const int d,
    __global const int* seg_lens,
    __global const float* h_all,
    __global const float* w_sal,
    __global const float* sal_alpha,
    __global const float* dsal_pool,
    __global float* dh_all,
    __global float* dsal_logits_out
) {
    int s = get_group_id(0);
    if (s >= S) return;
    int lid = get_local_id(0);
    int slen = seg_lens[s];
    __local float da[64];
    __local float ds_loc[64];
    if (lid < L) {
        if (lid < slen) {
            float acc = 0.0f;
            int base = (s * L + lid) * d;
            for (int k = 0; k < d; ++k) acc += h_all[base + k] * dsal_pool[s * d + k];
            da[lid] = acc;
        } else {
            da[lid] = 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float dot = 0.0f;
        for (int l = 0; l < slen; ++l) dot += da[l] * sal_alpha[s * L + l];
        for (int l = 0; l < L; ++l) {
            float v = (l < slen) ? (sal_alpha[s * L + l] * (da[l] - dot)) : 0.0f;
            ds_loc[l] = v;
            dsal_logits_out[s * L + l] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = lid; k < d; k += get_local_size(0)) {
        float dsp = dsal_pool[s * d + k];
        float ws = w_sal[k];
        for (int l = 0; l < slen; ++l) {
            dh_all[(s * L + l) * d + k] += sal_alpha[s * L + l] * dsp + ds_loc[l] * ws;
        }
    }
}

// Reduce dw_sal[k] = sum_{s,l} dsal_logits[s,l] * h_all[s,l,k]
__kernel void mt_w_sal_reduce(
    const int SL, const int d,
    __global const float* dsal_logits,
    __global const float* h_all,
    __global float* dw_sal
) {
    int k = get_global_id(0);
    if (k >= d) return;
    float acc = 0.0f;
    for (int i = 0; i < SL; ++i) acc += dsal_logits[i] * h_all[i * d + k];
    dw_sal[k] += acc;
}

// c_vec = h_end + sal_pool + tanh(c_pre + b_c)
__kernel void mt_cvec_fwd(
    const int S, const int d,
    __global const float* h_end,
    __global const float* sal_pool,
    __global const float* c_pre,
    __global const float* b_c,
    __global float* c_nonlin,
    __global float* c_raw
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    float cn = tanh(c_pre[gid] + b_c[k]);
    c_nonlin[gid] = cn;
    c_raw[gid] = h_end[gid] + sal_pool[gid] + cn;
}

__kernel void mt_cvec_bwd(
    const int S, const int d,
    __global const float* dc_raw,
    __global const float* c_nonlin,
    __global float* dc_pre
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    float cn = c_nonlin[gid];
    dc_pre[gid] = dc_raw[gid] * (1.0f - cn * cn);
}

// 4. prev_link forward & backward (per-document boundary respected!)
__kernel void mt_prev_link_fwd(
    const int S, const int d,
    __global const int* seg_has_prev,
    __global const float* c_raw,
    __global const float* u_pre,
    __global const float* b_u,
    __global const float* g_pre,
    __global const float* b_g,
    __global float* u_prev,
    __global float* g_prev,
    __global float* c_linked
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    float u = tanh(u_pre[gid] + b_u[k]);
    float g = fast_sigmoid(g_pre[gid] + b_g[k]);
    u_prev[gid] = u;
    g_prev[gid] = g;
    c_linked[gid] = seg_has_prev[s] ? (c_raw[gid] + g * u) : c_raw[gid];
}

__kernel void mt_prev_link_bwd(
    const int S, const int d,
    __global const int* seg_has_prev,
    __global const float* dc_linked,
    __global const float* u_prev,
    __global const float* g_prev,
    __global float* da_prev,
    __global float* dz_prev
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int s = gid / d;
    if (seg_has_prev[s]) {
        float dcl = dc_linked[gid];
        float u = u_prev[gid];
        float g = g_prev[gid];
        da_prev[gid] = dcl * g * (1.0f - u * u);
        dz_prev[gid] = dcl * u * g * (1.0f - g);
    } else {
        da_prev[gid] = 0.0f;
        dz_prev[gid] = 0.0f;
    }
}

__kernel void mt_prev_shift_fwd(
    const int S, const int d,
    __global const int* seg_has_prev,
    __global const float* c_raw,
    __global float* c_prev
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    c_prev[gid] = seg_has_prev[s] ? c_raw[(s - 1) * d + k] : 0.0f;
}

__kernel void mt_prev_shift_bwd(
    const int S, const int d,
    __global const int* seg_has_prev,
    __global const float* dc_prev,
    __global float* dc_raw
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    if (s + 1 < S && seg_has_prev[s + 1]) {
        dc_raw[gid] += dc_prev[(s + 1) * d + k];
    }
}

// 5. LayerNorm forward & backward (1 work-group of 64 threads per row)
__kernel void mt_layernorm_fwd(
    const int N, const int d,
    __global const float* x,
    __global const float* gamma,
    __global const float* beta,
    __global float* out,
    __global float* x_hat,
    __global float* inv_std_out
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * d;
    __local float smem[64];
    float s = 0.0f;
    for (int k = lid; k < d; k += 64) s += x[base + k];
    smem[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) smem[lid] += smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float mean = smem[0] / (float)d;
    barrier(CLK_LOCAL_MEM_FENCE);

    float v = 0.0f;
    for (int k = lid; k < d; k += 64) {
        float diff = x[base + k] - mean;
        v += diff * diff;
    }
    smem[lid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) smem[lid] += smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float inv_std = rsqrt(smem[0] / (float)d + 1e-5f);
    if (lid == 0) inv_std_out[row] = inv_std;
    for (int k = lid; k < d; k += 64) {
        float xh = (x[base + k] - mean) * inv_std;
        x_hat[base + k] = xh;
        out[base + k] = xh * gamma[k] + beta[k];
    }
}

__kernel void mt_layernorm_bwd_dx(
    const int N, const int d,
    __global const float* dout,
    __global const float* x_hat,
    __global const float* inv_std_in,
    __global const float* gamma,
    __global float* dx
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * d;
    __local float s1[64];
    __local float s2[64];
    float a1 = 0.0f, a2 = 0.0f;
    for (int k = lid; k < d; k += 64) {
        float dxh = dout[base + k] * gamma[k];
        a1 += dxh;
        a2 += dxh * x_hat[base + k];
    }
    s1[lid] = a1;
    s2[lid] = a2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 32; o > 0; o >>= 1) {
        if (lid < o) { s1[lid] += s1[lid + o]; s2[lid] += s2[lid + o]; }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float sum1 = s1[0], sum2 = s2[0];
    float inv_d = inv_std_in[row] / (float)d;
    for (int k = lid; k < d; k += 64) {
        float xh = x_hat[base + k];
        float dxh = dout[base + k] * gamma[k];
        dx[base + k] = inv_d * ((float)d * dxh - sum1 - xh * sum2);
    }
}

__kernel void mt_layernorm_bwd_gb(
    const int N, const int d,
    __global const float* dout,
    __global const float* x_hat,
    __global float* dgamma,
    __global float* dbeta
) {
    int k = get_global_id(0);
    if (k >= d) return;
    float dg = 0.0f, db = 0.0f;
    for (int r = 0; r < N; ++r) {
        float do_rk = dout[r * d + k];
        dg += do_rk * x_hat[r * d + k];
        db += do_rk;
    }
    dgamma[k] += dg;
    dbeta[k] += db;
}

// 6. Gather initial query states s[q] = h_all[q_seg[q], q_loc[q]] and deep scatter h_cur[q_seg, q_loc] = s_next
__kernel void mt_gather_q(
    const int N, const int L, const int d,
    __global const int* q_seg,
    __global const int* q_loc,
    __global const float* h_all,
    __global float* s_out
) {
    int gid = get_global_id(0);
    if (gid >= N * d) return;
    int k = gid % d;
    int q = gid / d;
    s_out[gid] = h_all[(q_seg[q] * L + q_loc[q]) * d + k];
}

__kernel void mt_scatter_q_overwrite(
    const int N, const int L, const int d,
    __global const int* q_seg,
    __global const int* q_loc,
    __global const float* s_in,
    __global float* h_dst
) {
    int gid = get_global_id(0);
    if (gid >= N * d) return;
    int k = gid % d;
    int q = gid / d;
    h_dst[(q_seg[q] * L + q_loc[q]) * d + k] = s_in[gid];
}

__kernel void mt_scatter_q_add(
    const int N, const int L, const int d,
    __global const int* q_seg,
    __global const int* q_loc,
    __global const float* ds_in,
    __global float* dh_dst
) {
    int gid = get_global_id(0);
    if (gid >= N * d) return;
    int k = gid % d;
    int q = gid / d;
    dh_dst[(q_seg[q] * L + q_loc[q]) * d + k] += ds_in[gid];
}

__kernel void mt_deep_bwd_extract_zero(
    const int N, const int L, const int d,
    __global const int* q_seg,
    __global const int* q_loc,
    __global float* dh_cur,
    __global float* ds
) {
    int gid = get_global_id(0);
    if (gid >= N * d) return;
    int k = gid % d;
    int q = gid / d;
    int pos = (q_seg[q] * L + q_loc[q]) * d + k;
    ds[gid] += dh_cur[pos];
    dh_cur[pos] = 0.0f;
}

// 7. Elementwise bias+tanh fwd/bwd and residual add
__kernel void mt_add_bias_tanh_fwd(
    const int N, const int D,
    __global const float* x_pre,
    __global const float* bias,
    __global float* out
) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    out[gid] = tanh(x_pre[gid] + bias[gid % D]);
}

__kernel void mt_add_bias_tanh_res_fwd(
    const int N, const int D,
    __global const float* x_pre,
    __global const float* bias,
    __global const float* res,
    __global float* nl_out,
    __global float* out
) {
    int gid = get_global_id(0);
    if (gid >= N * D) return;
    float y = tanh(x_pre[gid] + bias[gid % D]);
    nl_out[gid] = y;
    out[gid] = res[gid] + y;
}

__kernel void mt_tanh_bwd(
    const int total,
    __global const float* dout,
    __global const float* y,
    __global float* dpre
) {
    int gid = get_global_id(0);
    if (gid >= total) return;
    float v = y[gid];
    dpre[gid] = dout[gid] * (1.0f - v * v);
}

__kernel void mt_res_bias_add(
    const int N, const int d,
    __global const float* base_x,
    __global const float* delta,
    __global const float* bias,
    __global float* out
) {
    int gid = get_global_id(0);
    if (gid >= N * d) return;
    out[gid] = base_x[gid] + delta[gid] + bias[gid % d];
}

// 8. Level-2 Section pooling (salience softmax over M passages + inv_sqrt_cnt residual sum)
__kernel void mt_sec_pool_fwd(
    const int G, const int d,
    __global const int* sec_p_start,
    __global const int* sec_p_end,
    __global const float* c_mat,
    __global const float* w_sec_sal,
    __global float* sec_alpha,
    __global float* sec_pool,
    __global float* sec_sum_out
) {
    int g = get_group_id(0);
    if (g >= G) return;
    int lid = get_local_id(0);
    int p0 = sec_p_start[g];
    int p1 = sec_p_end[g];
    int cnt = p1 - p0;
    float inv_sc = rsqrt(fmax((float)cnt, 1.0f));
    __local float sc[32];
    if (lid < cnt) {
        float acc = 0.0f;
        int base = (p0 + lid) * d;
        for (int k = 0; k < d; ++k) acc += c_mat[base + k] * w_sec_sal[k];
        sc[lid] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float mx = -1e30f;
        for (int i = 0; i < cnt; ++i) if (sc[i] > mx) mx = sc[i];
        float sm = 0.0f;
        for (int i = 0; i < cnt; ++i) {
            float e = exp(clamp(sc[i] - mx, -30.0f, 0.0f));
            sc[i] = e;
            sm += e;
        }
        sm = fmax(sm, 1e-12f);
        for (int i = 0; i < cnt; ++i) {
            sc[i] /= sm;
            sec_alpha[p0 + i] = sc[i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = lid; k < d; k += get_local_size(0)) {
        float acc = 0.0f;
        float rsum = 0.0f;
        for (int i = 0; i < cnt; ++i) {
            float cv = c_mat[(p0 + i) * d + k];
            acc += sc[i] * cv;
            rsum += cv;
        }
        sec_pool[g * d + k] = acc;
        sec_sum_out[g * d + k] = rsum * inv_sc;
    }
}

__kernel void mt_sec_pool_bwd(
    const int G, const int d,
    __global const int* sec_p_start,
    __global const int* sec_p_end,
    __global const float* c_mat,
    __global const float* w_sec_sal,
    __global const float* sec_alpha,
    __global const float* dsec_pool,
    __global const float* dsec_raw,
    __global float* dc_mat,
    __global float* dsec_sal_logits
) {
    int g = get_group_id(0);
    if (g >= G) return;
    int lid = get_local_id(0);
    int p0 = sec_p_start[g];
    int p1 = sec_p_end[g];
    int cnt = p1 - p0;
    float inv_sc = rsqrt(fmax((float)cnt, 1.0f));
    __local float da[32];
    __local float dsl[32];
    if (lid < cnt) {
        float acc = 0.0f;
        int base = (p0 + lid) * d;
        for (int k = 0; k < d; ++k) acc += c_mat[base + k] * dsec_pool[g * d + k];
        da[lid] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        float dot = 0.0f;
        for (int i = 0; i < cnt; ++i) dot += da[i] * sec_alpha[p0 + i];
        for (int i = 0; i < cnt; ++i) {
            float v = sec_alpha[p0 + i] * (da[i] - dot);
            dsl[i] = v;
            dsec_sal_logits[p0 + i] = v;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int k = lid; k < d; k += get_local_size(0)) {
        float dsp = dsec_pool[g * d + k];
        float dsr = dsec_raw[g * d + k] * inv_sc;
        float ws = w_sec_sal[k];
        for (int i = 0; i < cnt; ++i) {
            dc_mat[(p0 + i) * d + k] += dsr + sec_alpha[p0 + i] * dsp + dsl[i] * ws;
        }
    }
}

// 9. Flash-style Unified Tree + Section + Local + PrevLeaves Attention Forward
//    1 thread per (q, h) -> fits entirely in private registers, zero 4D global tensors!
//    Slot layout per (q, h) of stride K_stride = max_p + L + (use_prev ? L : 0) + 1:
//      [0 .. max_p-1]              : prior passages p = p_lo .. qs-1
//      [max_p .. max_p+L-1]        : local leaves l = 0 .. ql in segment qs
//      [max_p+L .. max_p+2L-1]     : prev leaves l = 0 .. seg_lens[qs-1]-1 (if use_prev)
//      [K_stride - 1]              : null slot
__kernel void mt_unified_attn_fwd(
    const int N, const int H, const int dk, const int L,
    const int max_p, const int use_local, const int use_prev,
    const int sec_size, const float sec_prior, const int K_stride,
    __global const int* q_seg,
    __global const int* q_loc,
    __global const int* q_doc_p0,
    __global const int* seg_lens,
    __global const int* seg_to_sec,
    __global const int* sec_p_end,
    __global const float* Q,       // (N, H*dk)
    __global const float* K_pass,  // (S, H*dk)
    __global const float* V_pass,  // (S, H*dk)
    __global const float* K_sec,   // (G, H*dk) or dummy
    __global const float* K_loc,   // (S*L, H*dk) or dummy
    __global const float* V_loc,   // (S*L, H*dk) or dummy
    __global const float* rec_w,   // (H,)
    __global const float* loc_rec_w, // (H,)
    __global const float* null_b,  // (H,)
    __global float* M_out,         // (N, H*dk)
    __global float* attn_out       // (N*H, K_stride)
) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int h = gid % H;
    int q = gid / H;
    int d = H * dk;
    int qs = q_seg[q];
    int ql = q_loc[q];
    int p0 = q_doc_p0[q];
    int p_lo = max(p0, qs - max_p);
    int n_p = qs - p_lo;
    float scale = rsqrt((float)dk);
    float rw = rec_w[h];
    float lrw = use_local ? loc_rec_w[h] : 0.0f;

    float qv[64];
    int q_base = q * d + h * dk;
    for (int k = 0; k < dk; ++k) qv[k] = Q[q_base + k];

    // Precompute completed section scores for this query's doc if sec_size > 0
    float sec_sc[MAX_SEC];
    int g0 = (sec_size > 0) ? seg_to_sec[p0] : 0;
    int q_sec = (sec_size > 0) ? seg_to_sec[qs] : 0;
    int n_g = (sec_size > 0) ? min(q_sec - g0, MAX_SEC) : 0;
    for (int gi = 0; gi < n_g; ++gi) {
        int g_id = g0 + gi;
        int kb = g_id * d + h * dk;
        float dot = 0.0f;
        for (int k = 0; k < dk; ++k) dot += qv[k] * K_sec[kb + k];
        int sec_end_p = sec_p_end[g_id] - 1;
        float sdiff = fmax((float)(qs - sec_end_p), 0.0f);
        sec_sc[gi] = dot * scale - rw * log(1.0f + sdiff);
    }

    float sc[MAX_K];
    for (int i = 0; i < K_stride; ++i) sc[i] = -1e9f;

    // 1. Prior passages
    for (int pi = 0; pi < n_p; ++pi) {
        int p_id = p_lo + pi;
        int kb = p_id * d + h * dk;
        float dot = 0.0f;
        for (int k = 0; k < dk; ++k) dot += qv[k] * K_pass[kb + k];
        float val = dot * scale - rw * log(1.0f + (float)(qs - p_id));
        if (sec_size > 0) {
            int g_id = seg_to_sec[p_id];
            if (g_id < q_sec && (g_id - g0) < n_g) {
                val += sec_prior * sec_sc[g_id - g0];
            }
        }
        sc[pi] = val;
    }

    // 2. Local leaves
    if (use_local) {
        for (int l = 0; l <= ql; ++l) {
            int kb = (qs * L + l) * d + h * dk;
            float dot = 0.0f;
            for (int k = 0; k < dk; ++k) dot += qv[k] * K_loc[kb + k];
            sc[max_p + l] = dot * scale - lrw * log(1.0f + (float)(ql - l));
        }
        if (use_prev && qs > p0) {
            int prev_s = qs - 1;
            int plen = seg_lens[prev_s];
            for (int l = 0; l < plen; ++l) {
                int kb = (prev_s * L + l) * d + h * dk;
                float dot = 0.0f;
                for (int k = 0; k < dk; ++k) dot += qv[k] * K_loc[kb + k];
                sc[max_p + L + l] = dot * scale - lrw * log(1.0f + (float)(ql + plen - l));
            }
        }
    }

    // 3. Null slot
    sc[K_stride - 1] = null_b[h];

    // Softmax
    float mx = sc[K_stride - 1];
    for (int i = 0; i < K_stride - 1; ++i) if (sc[i] > mx) mx = sc[i];
    float sm = 0.0f;
    for (int i = 0; i < K_stride; ++i) {
        float e = (sc[i] > -1e8f) ? exp(clamp(sc[i] - mx, -30.0f, 0.0f)) : 0.0f;
        sc[i] = e;
        sm += e;
    }
    float inv_sm = 1.0f / fmax(sm, 1e-12f);
    int a_base = gid * K_stride;
    for (int i = 0; i < K_stride; ++i) {
        sc[i] *= inv_sm;
        attn_out[a_base + i] = sc[i];
    }

    // Weighted value sum
    float out_v[64];
    for (int k = 0; k < dk; ++k) out_v[k] = 0.0f;
    for (int pi = 0; pi < n_p; ++pi) {
        float w = sc[pi];
        int vb = (p_lo + pi) * d + h * dk;
        for (int k = 0; k < dk; ++k) out_v[k] += w * V_pass[vb + k];
    }
    if (use_local) {
        for (int l = 0; l <= ql; ++l) {
            float w = sc[max_p + l];
            int vb = (qs * L + l) * d + h * dk;
            for (int k = 0; k < dk; ++k) out_v[k] += w * V_loc[vb + k];
        }
        if (use_prev && qs > p0) {
            int prev_s = qs - 1;
            int plen = seg_lens[prev_s];
            for (int l = 0; l < plen; ++l) {
                float w = sc[max_p + L + l];
                int vb = (prev_s * L + l) * d + h * dk;
                for (int k = 0; k < dk; ++k) out_v[k] += w * V_loc[vb + k];
            }
        }
    }
    for (int k = 0; k < dk; ++k) M_out[q_base + k] = out_v[k];
}

// 10. Unified Attention Backward Step A: per (q, h) computes d_scores, dQ, and per-query scalar grads
__kernel void mt_unified_attn_bwd_q(
    const int N, const int H, const int dk, const int L,
    const int max_p, const int use_local, const int use_prev,
    const int sec_size, const float sec_prior, const int K_stride,
    __global const int* q_seg,
    __global const int* q_loc,
    __global const int* q_doc_p0,
    __global const int* seg_lens,
    __global const int* seg_to_sec,
    __global const int* sec_p_end,
    __global const float* K_pass,
    __global const float* V_pass,
    __global const float* K_sec,
    __global const float* K_loc,
    __global const float* V_loc,
    __global const float* attn_in,
    __global const float* dM_in,
    __global float* dQ_out,
    __global float* d_scores_out,
    __global float* d_rec_rows,      // (N, H)
    __global float* d_loc_rec_rows,  // (N, H)
    __global float* d_null_rows      // (N, H)
) {
    int gid = get_global_id(0);
    if (gid >= N * H) return;
    int h = gid % H;
    int q = gid / H;
    int d = H * dk;
    int qs = q_seg[q];
    int ql = q_loc[q];
    int p0 = q_doc_p0[q];
    int p_lo = max(p0, qs - max_p);
    int n_p = qs - p_lo;
    float scale = rsqrt((float)dk);
    int q_base = q * d + h * dk;
    int a_base = gid * K_stride;

    float dm[64];
    for (int k = 0; k < dk; ++k) dm[k] = dM_in[q_base + k];

    float da[MAX_K];
    float att[MAX_K];
    float dot_sum = 0.0f;
    for (int i = 0; i < K_stride; ++i) {
        da[i] = 0.0f;
        att[i] = attn_in[a_base + i];
    }

    for (int pi = 0; pi < n_p; ++pi) {
        int vb = (p_lo + pi) * d + h * dk;
        float v = 0.0f;
        for (int k = 0; k < dk; ++k) v += dm[k] * V_pass[vb + k];
        da[pi] = v;
        dot_sum += v * att[pi];
    }
    if (use_local) {
        for (int l = 0; l <= ql; ++l) {
            int vb = (qs * L + l) * d + h * dk;
            float v = 0.0f;
            for (int k = 0; k < dk; ++k) v += dm[k] * V_loc[vb + k];
            da[max_p + l] = v;
            dot_sum += v * att[max_p + l];
        }
        if (use_prev && qs > p0) {
            int prev_s = qs - 1;
            int plen = seg_lens[prev_s];
            for (int l = 0; l < plen; ++l) {
                int vb = (prev_s * L + l) * d + h * dk;
                float v = 0.0f;
                for (int k = 0; k < dk; ++k) v += dm[k] * V_loc[vb + k];
                da[max_p + L + l] = v;
                dot_sum += v * att[max_p + L + l];
            }
        }
    }

    float dq[64];
    for (int k = 0; k < dk; ++k) dq[k] = 0.0f;
    float d_rec_acc = 0.0f;
    float d_loc_rec_acc = 0.0f;

    int q_sec = (sec_size > 0) ? seg_to_sec[qs] : 0;

    for (int i = 0; i < K_stride; ++i) d_scores_out[a_base + i] = 0.0f;

    for (int pi = 0; pi < n_p; ++pi) {
        int p_id = p_lo + pi;
        float ds = att[pi] * (da[pi] - dot_sum);
        d_scores_out[a_base + pi] = ds;
        d_rec_acc += -ds * log(1.0f + (float)(qs - p_id));
        int kb = p_id * d + h * dk;
        for (int k = 0; k < dk; ++k) dq[k] += ds * K_pass[kb + k];
        if (sec_size > 0) {
            int g_id = seg_to_sec[p_id];
            if (g_id < q_sec) {
                float ds_sec = sec_prior * ds;
                int sec_end_p = sec_p_end[g_id] - 1;
                float sdiff = fmax((float)(qs - sec_end_p), 0.0f);
                d_rec_acc += -ds_sec * log(1.0f + sdiff);
                int skb = g_id * d + h * dk;
                for (int k = 0; k < dk; ++k) dq[k] += ds_sec * K_sec[skb + k];
            }
        }
    }

    if (use_local) {
        for (int l = 0; l <= ql; ++l) {
            float ds = att[max_p + l] * (da[max_p + l] - dot_sum);
            d_scores_out[a_base + max_p + l] = ds;
            d_loc_rec_acc += -ds * log(1.0f + (float)(ql - l));
            int kb = (qs * L + l) * d + h * dk;
            for (int k = 0; k < dk; ++k) dq[k] += ds * K_loc[kb + k];
        }
        if (use_prev && qs > p0) {
            int prev_s = qs - 1;
            int plen = seg_lens[prev_s];
            for (int l = 0; l < plen; ++l) {
                float ds = att[max_p + L + l] * (da[max_p + L + l] - dot_sum);
                d_scores_out[a_base + max_p + L + l] = ds;
                d_loc_rec_acc += -ds * log(1.0f + (float)(ql + plen - l));
                int kb = (prev_s * L + l) * d + h * dk;
                for (int k = 0; k < dk; ++k) dq[k] += ds * K_loc[kb + k];
            }
        }
    }

    for (int k = 0; k < dk; ++k) dQ_out[q_base + k] = dq[k] * scale;
    d_rec_rows[gid] = d_rec_acc;
    d_loc_rec_rows[gid] = d_loc_rec_acc;
    d_null_rows[gid] = att[K_stride - 1] * (-dot_sum);
}

// 11. Deterministic zero-atomic KV backward for Passages: 1 thread per (s, h)
__kernel void mt_attn_bwd_kv_pass(
    const int S, const int H, const int dk, const int max_p, const int K_stride,
    __global const int* seg_doc_p0,
    __global const int* seg_doc_p1,
    __global const int* seg_q_start,
    __global const int* seg_q_end,
    __global const float* Q,
    __global const float* dM_in,
    __global const float* attn_in,
    __global const float* d_scores_in,
    __global float* dK_pass,
    __global float* dV_pass
) {
    int gid = get_global_id(0);
    if (gid >= S * H) return;
    int h = gid % H;
    int s = gid / H;
    int d = H * dk;
    int p0 = seg_doc_p0[s];
    int p1 = seg_doc_p1[s];
    int qs_hi = min(p1, s + max_p + 1);
    float scale = rsqrt((float)dk);

    float dkv[64], dvv[64];
    for (int k = 0; k < dk; ++k) { dkv[k] = 0.0f; dvv[k] = 0.0f; }

    for (int qs = s + 1; qs < qs_hi; ++qs) {
        int p_lo = max(p0, qs - max_p);
        int pi = s - p_lo;
        int q0 = seg_q_start[qs];
        int q1 = seg_q_end[qs];
        for (int q = q0; q < q1; ++q) {
            int a_idx = (q * H + h) * K_stride + pi;
            float ds = d_scores_in[a_idx];
            float aw = attn_in[a_idx];
            int qb = q * d + h * dk;
            for (int k = 0; k < dk; ++k) {
                dkv[k] += ds * Q[qb + k];
                dvv[k] += aw * dM_in[qb + k];
            }
        }
    }
    int sb = s * d + h * dk;
    for (int k = 0; k < dk; ++k) {
        dK_pass[sb + k] = dkv[k] * scale;
        dV_pass[sb + k] = dvv[k];
    }
}

// 12. Deterministic zero-atomic K backward for Level-2 Sections: 1 thread per (g, h)
__kernel void mt_attn_bwd_k_sec(
    const int G, const int H, const int dk, const int max_p, const float sec_prior, const int K_stride,
    __global const int* sec_p_start,
    __global const int* sec_p_end,
    __global const int* seg_doc_p0,
    __global const int* seg_doc_p1,
    __global const int* seg_to_sec,
    __global const int* seg_q_start,
    __global const int* seg_q_end,
    __global const float* Q,
    __global const float* d_scores_in,
    __global float* dK_sec
) {
    int gid = get_global_id(0);
    if (gid >= G * H) return;
    int h = gid % H;
    int g = gid / H;
    int d = H * dk;
    int sp0 = sec_p_start[g];
    int sp1 = sec_p_end[g];
    if (sp1 <= sp0) {
        int gb = g * d + h * dk;
        for (int k = 0; k < dk; ++k) dK_sec[gb + k] = 0.0f;
        return;
    }
    int p0 = seg_doc_p0[sp0];
    int p1 = seg_doc_p1[sp0];
    int qs_hi = min(p1, sp1 - 1 + max_p + 1);
    float scale = rsqrt((float)dk);

    float dkv[64];
    for (int k = 0; k < dk; ++k) dkv[k] = 0.0f;

    for (int qs = sp1; qs < qs_hi; ++qs) {
        if (seg_to_sec[qs] <= g) continue;
        int p_lo = max(p0, qs - max_p);
        int lo = max(sp0, p_lo);
        int hi = min(sp1, qs);
        if (lo >= hi) continue;
        int q0 = seg_q_start[qs];
        int q1 = seg_q_end[qs];
        for (int q = q0; q < q1; ++q) {
            float ds_sum = 0.0f;
            int a_base = (q * H + h) * K_stride;
            for (int p_id = lo; p_id < hi; ++p_id) {
                ds_sum += d_scores_in[a_base + (p_id - p_lo)];
            }
            float w = sec_prior * ds_sum;
            int qb = q * d + h * dk;
            for (int k = 0; k < dk; ++k) dkv[k] += w * Q[qb + k];
        }
    }
    int gb = g * d + h * dk;
    for (int k = 0; k < dk; ++k) dK_sec[gb + k] = dkv[k] * scale;
}

// 13. Deterministic zero-atomic KV backward for Local + Prev Leaves: 1 thread per (s, l, h)
__kernel void mt_attn_bwd_kv_loc(
    const int S, const int L, const int H, const int dk,
    const int max_p, const int use_prev, const int K_stride,
    __global const int* seg_lens,
    __global const int* seg_doc_p1,
    __global const int* seg_q_start,
    __global const int* seg_q_end,
    __global const int* q_loc,
    __global const float* Q,
    __global const float* dM_in,
    __global const float* attn_in,
    __global const float* d_scores_in,
    __global float* dK_loc,
    __global float* dV_loc
) {
    int gid = get_global_id(0);
    if (gid >= S * L * H) return;
    int h = gid % H;
    int sl = gid / H;
    int l = sl % L;
    int s = sl / L;
    int d = H * dk;
    int ob = sl * d + h * dk;
    if (l >= seg_lens[s]) {
        for (int k = 0; k < dk; ++k) { dK_loc[ob + k] = 0.0f; dV_loc[ob + k] = 0.0f; }
        return;
    }
    float scale = rsqrt((float)dk);
    float dkv[64], dvv[64];
    for (int k = 0; k < dk; ++k) { dkv[k] = 0.0f; dvv[k] = 0.0f; }

    // Contribution from queries in SAME segment s (with q_loc >= l)
    int q0 = seg_q_start[s];
    int q1 = seg_q_end[s];
    for (int q = q0; q < q1; ++q) {
        if (q_loc[q] < l) continue;
        int a_idx = (q * H + h) * K_stride + max_p + l;
        float ds = d_scores_in[a_idx];
        float aw = attn_in[a_idx];
        int qb = q * d + h * dk;
        for (int k = 0; k < dk; ++k) {
            dkv[k] += ds * Q[qb + k];
            dvv[k] += aw * dM_in[qb + k];
        }
    }
    // Contribution from queries in NEXT segment s+1 (if use_prev and same doc)
    if (use_prev && (s + 1) < seg_doc_p1[s]) {
        int nq0 = seg_q_start[s + 1];
        int nq1 = seg_q_end[s + 1];
        for (int q = nq0; q < nq1; ++q) {
            int a_idx = (q * H + h) * K_stride + max_p + L + l;
            float ds = d_scores_in[a_idx];
            float aw = attn_in[a_idx];
            int qb = q * d + h * dk;
            for (int k = 0; k < dk; ++k) {
                dkv[k] += ds * Q[qb + k];
                dvv[k] += aw * dM_in[qb + k];
            }
        }
    }
    for (int k = 0; k < dk; ++k) {
        dK_loc[ob + k] = dkv[k] * scale;
        dV_loc[ob + k] = dvv[k];
    }
}

// 14. Two-Level Tree Leaf Pointer Forward: 1 thread per query q
__kernel void mt_ptr_fwd_q(
    const int N, const int L, const int d, const int max_p,
    __global const int* q_seg,
    __global const int* q_doc_p0,
    __global const int* q_tgt,
    __global const int* seg_lens,
    __global const int* seg_toks,
    __global const float* s_out,
    __global const float* Q_tree,
    __global const float* K_tree,
    __global const float* Q_ptr,
    __global const float* K_leaf,
    __global const float* rec_tree,
    __global const float* w_ptr_gate,
    __global const float* b_ptr_gate,
    __global float* a_tree_out,    // (N, max_p)
    __global float* hit_sum_out,   // (N, max_p)
    __global float* p_copy_y_out,  // (N,)
    __global float* ptr_gate_out   // (N,)
) {
    int q = get_global_id(0);
    if (q >= N) return;
    int qs = q_seg[q];
    int p0 = q_doc_p0[q];
    int p_lo = max(p0, qs - max_p);
    int n_p = qs - p_lo;
    int base_p = q * max_p;
    if (n_p <= 0) {
        for (int pi = 0; pi < max_p; ++pi) {
            a_tree_out[base_p + pi] = 0.0f;
            hit_sum_out[base_p + pi] = 0.0f;
        }
        p_copy_y_out[q] = 0.0f;
        ptr_gate_out[q] = 0.0f;
        return;
    }
    int y = q_tgt[q];
    float inv_sd = rsqrt((float)d);
    float rt = rec_tree[0];

    // Coarse passage distribution a_tree
    float sc[64];
    float mx = -1e30f;
    for (int pi = 0; pi < n_p; ++pi) {
        int p_id = p_lo + pi;
        float dot = 0.0f;
        for (int k = 0; k < d; ++k) dot += Q_tree[q * d + k] * K_tree[p_id * d + k];
        float v = dot * inv_sd - rt * log(1.0f + (float)(qs - p_id));
        sc[pi] = v;
        if (v > mx) mx = v;
    }
    float sm = 0.0f;
    for (int pi = 0; pi < n_p; ++pi) {
        float e = exp(clamp(sc[pi] - mx, -30.0f, 0.0f));
        sc[pi] = e;
        sm += e;
    }
    float inv_sm = 1.0f / fmax(sm, 1e-12f);
    for (int pi = 0; pi < n_p; ++pi) {
        sc[pi] *= inv_sm;
        a_tree_out[base_p + pi] = sc[pi];
    }
    for (int pi = n_p; pi < max_p; ++pi) {
        a_tree_out[base_p + pi] = 0.0f;
        hit_sum_out[base_p + pi] = 0.0f;
    }

    // Fine leaf distribution a_local within each prior passage -> hit_sum[pi]
    float p_copy_y = 0.0f;
    for (int pi = 0; pi < n_p; ++pi) {
        int p_id = p_lo + pi;
        int slen = seg_lens[p_id];
        int any_hit = 0;
        for (int l = 0; l < slen; ++l) {
            if (seg_toks[p_id * L + l] == y) { any_hit = 1; break; }
        }
        if (!any_hit) {
            hit_sum_out[base_p + pi] = 0.0f;
            continue;
        }
        float lsc[64];
        float lmx = -1e30f;
        for (int l = 0; l < slen; ++l) {
            float dot = 0.0f;
            int kb = (p_id * L + l) * d;
            for (int k = 0; k < d; ++k) dot += Q_ptr[q * d + k] * K_leaf[kb + k];
            float v = dot * inv_sd;
            lsc[l] = v;
            if (v > lmx) lmx = v;
        }
        float lsm = 0.0f;
        float hsm = 0.0f;
        for (int l = 0; l < slen; ++l) {
            float e = exp(clamp(lsc[l] - lmx, -30.0f, 0.0f));
            lsm += e;
            if (seg_toks[p_id * L + l] == y) hsm += e;
        }
        float hs = hsm / fmax(lsm, 1e-12f);
        hit_sum_out[base_p + pi] = hs;
        p_copy_y += sc[pi] * hs;
    }

    float g_dot = b_ptr_gate[0];
    for (int k = 0; k < d; ++k) g_dot += s_out[q * d + k] * w_ptr_gate[k];
    float gate = fast_sigmoid(g_dot);
    p_copy_y_out[q] = p_copy_y;
    ptr_gate_out[q] = gate;
}

// 15a. Plain Vocab Softmax CE with exact valid-target (tgt > 0) masking & inv_N_valid scaling
__kernel void mt_vocab_softmax_ce(
    const int N, const int V, const float inv_N_valid,
    __global const float* b_out,
    __global const int* q_tgt,
    __global float* logits_and_dL,
    __global float* row_losses
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * V;
    int tgt = q_tgt[row];
    if (tgt <= 0 || tgt >= V) {
        if (lid == 0) row_losses[row] = 0.0f;
        for (int c = lid; c < V; c += 256) logits_and_dL[base + c] = 0.0f;
        return;
    }
    __local float smem[256];
    float lmax = -1e30f;
    for (int c = lid; c < V; c += 256) {
        float v = logits_and_dL[base + c] + b_out[c];
        logits_and_dL[base + c] = v;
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
        logits_and_dL[base + c] = p * inv_N_valid;
    }
}

// 15. Fused Vocab Softmax + Pointer Mixture Cross-Entropy & Exact d_vlogits (1 WG of 256 per row)
__kernel void mt_vocab_softmax_ptr_ce(
    const int N, const int V, const float inv_N,
    __global const float* b_out,
    __global const int* q_tgt,
    __global const int* q_seg,
    __global const int* q_doc_p0,
    __global const float* p_copy_y_in,
    __global const float* ptr_gate_in,
    __global float* logits_and_dL,
    __global float* row_losses,
    __global float* d_gate_raw_out,
    __global float* coeff_ptr_out
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * V;
    int tgt = q_tgt[row];
    if (tgt <= 0 || tgt >= V) {
        if (lid == 0) {
            row_losses[row] = 0.0f;
            d_gate_raw_out[row] = 0.0f;
            coeff_ptr_out[row] = 0.0f;
        }
        for (int c = lid; c < V; c += 256) logits_and_dL[base + c] = 0.0f;
        return;
    }
    __local float smem[256];
    __local float s_dpvy;

    float lmax = -1e30f;
    for (int c = lid; c < V; c += 256) {
        float v = logits_and_dL[base + c] + b_out[c];
        logits_and_dL[base + c] = v;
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

    if (lid == 0) {
        float pv_y = logits_and_dL[base + tgt] * inv_sum;
        float gate = ptr_gate_in[row];
        float p_cp = p_copy_y_in[row];
        float p_true = fmax((1.0f - gate) * pv_y + gate * p_cp, 1e-12f);
        row_losses[row] = -log(p_true);
        float inv_n_pt = -inv_N / p_true;
        float d_pv_y = inv_n_pt * (1.0f - gate);
        s_dpvy = d_pv_y * pv_y;
        int has_p = (q_seg[row] > q_doc_p0[row]) ? 1 : 0;
        d_gate_raw_out[row] = has_p ? (inv_n_pt * (p_cp - pv_y) * gate * (1.0f - gate)) : 0.0f;
        coeff_ptr_out[row] = inv_n_pt * gate;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float dpvy_pv = s_dpvy;
    for (int c = lid; c < V; c += 256) {
        float pv = logits_and_dL[base + c] * inv_sum;
        float dl = -dpvy_pv * pv + ((c == tgt) ? dpvy_pv : 0.0f);
        logits_and_dL[base + c] = dl;
    }
}

// 15b. Unified Soft-Target Rule Distillation + Hard CE (+ optional Pointer Mixture), 1 WG of 256 per row
__kernel void mt_vocab_softmax_soft_ce(
    const int N, const int V, const float inv_N, const int use_ptr,
    __global const float* b_out,
    __global const int* q_tgt,
    __global const int* q_seg,
    __global const int* q_doc_p0,
    __global const float* p_copy_y_in,
    __global const float* ptr_gate_in,
    __global const float* soft_w_in,       // (N,) in [0, 1]
    __global const float* teacher_probs,   // (N, V)
    __global float* logits_and_dL,
    __global float* row_losses,
    __global float* d_gate_raw_out,
    __global float* coeff_ptr_out
) {
    int row = get_group_id(0);
    if (row >= N) return;
    int lid = get_local_id(0);
    int base = row * V;
    int tgt = q_tgt[row];
    if (tgt <= 0 || tgt >= V) {
        if (lid == 0) {
            row_losses[row] = 0.0f;
            if (use_ptr) {
                d_gate_raw_out[row] = 0.0f;
                coeff_ptr_out[row] = 0.0f;
            }
        }
        for (int c = lid; c < V; c += 256) logits_and_dL[base + c] = 0.0f;
        return;
    }
    float ws = soft_w_in[row];
    float wh = 1.0f - ws;
    __local float smem[256];
    __local float s_dpvy;

    float lmax = -1e30f;
    for (int c = lid; c < V; c += 256) {
        float v = logits_and_dL[base + c] + b_out[c];
        logits_and_dL[base + c] = v;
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
    barrier(CLK_LOCAL_MEM_FENCE);

    // Parallel soft cross-entropy sum when ws > 0
    float local_soft = 0.0f;
    if (ws > 0.0f) {
        for (int c = lid; c < V; c += 256) {
            float tp = teacher_probs[base + c];
            if (tp > 0.0f) {
                float pv = logits_and_dL[base + c] * inv_sum;
                local_soft -= tp * log(fmax(pv, 1e-12f));
            }
        }
    }
    smem[lid] = local_soft;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int o = 128; o > 0; o >>= 1) {
        if (lid < o) smem[lid] += smem[lid + o];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float soft_ce = smem[0];

    if (lid == 0) {
        float pv_y = logits_and_dL[base + tgt] * inv_sum;
        if (use_ptr) {
            float gate = ptr_gate_in[row];
            float p_cp = p_copy_y_in[row];
            float p_true = fmax((1.0f - gate) * pv_y + gate * p_cp, 1e-12f);
            row_losses[row] = wh * (-log(p_true)) + ws * soft_ce;
            float inv_n_pt = -wh * inv_N / p_true;
            float d_pv_y = inv_n_pt * (1.0f - gate);
            s_dpvy = d_pv_y * pv_y;
            int has_p = (q_seg[row] > q_doc_p0[row]) ? 1 : 0;
            d_gate_raw_out[row] = has_p ? (inv_n_pt * (p_cp - pv_y) * gate * (1.0f - gate)) : 0.0f;
            coeff_ptr_out[row] = inv_n_pt * gate;
        } else {
            row_losses[row] = wh * (-log(fmax(pv_y, 1e-12f))) + ws * soft_ce;
            s_dpvy = 0.0f;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float dpvy_pv = s_dpvy;
    for (int c = lid; c < V; c += 256) {
        float pv = logits_and_dL[base + c] * inv_sum;
        float dl;
        if (use_ptr) {
            dl = (-dpvy_pv * pv + ((c == tgt) ? dpvy_pv : 0.0f));
            if (ws > 0.0f) dl += ws * (pv - teacher_probs[base + c]) * inv_N;
        } else {
            float t_eff = ((c == tgt) ? wh : 0.0f) + (ws > 0.0f ? ws * teacher_probs[base + c] : 0.0f);
            dl = (pv - t_eff) * inv_N;
        }
        logits_and_dL[base + c] = dl;
    }
}

// 16. Leaf Pointer Backward Step A: per query q -> d_tree_scores, d_leaf_scores, dQ_tree, dQ_ptr, d_rec_tree, ds_gate
__kernel void mt_ptr_bwd_q(
    const int N, const int L, const int d, const int max_p,
    __global const int* q_seg,
    __global const int* q_doc_p0,
    __global const int* q_tgt,
    __global const int* seg_lens,
    __global const int* seg_toks,
    __global const float* K_tree,
    __global const float* Q_ptr,
    __global const float* K_leaf,
    __global const float* a_tree_in,
    __global const float* hit_sum_in,
    __global const float* coeff_ptr_in,
    __global const float* d_gate_raw_in,
    __global const float* w_ptr_gate,
    __global float* d_tree_scores_out,  // (N, max_p)
    __global float* d_leaf_scores_out,  // (N, max_p, L)
    __global float* dQ_tree_out,        // (N, d)
    __global float* dQ_ptr_out,         // (N, d)
    __global float* d_rec_tree_rows,    // (N,)
    __global float* ds_out_accum        // (N, d) += d_gate_raw * w_ptr_gate
) {
    int q = get_global_id(0);
    if (q >= N) return;
    float dgr = d_gate_raw_in[q];
    for (int k = 0; k < d; ++k) {
        ds_out_accum[q * d + k] += dgr * w_ptr_gate[k];
        dQ_tree_out[q * d + k] = 0.0f;
        dQ_ptr_out[q * d + k] = 0.0f;
    }
    int qs = q_seg[q];
    int p0 = q_doc_p0[q];
    int p_lo = max(p0, qs - max_p);
    int n_p = qs - p_lo;
    int base_p = q * max_p;
    if (n_p <= 0) {
        for (int pi = 0; pi < max_p; ++pi) d_tree_scores_out[base_p + pi] = 0.0f;
        d_rec_tree_rows[q] = 0.0f;
        return;
    }

    int y = q_tgt[q];
    float coeff = coeff_ptr_in[q];
    if (y <= 0 || coeff == 0.0f) {
        for (int pi = 0; pi < max_p; ++pi) {
            d_tree_scores_out[base_p + pi] = 0.0f;
            int lb = (base_p + pi) * L;
            for (int l = 0; l < L; ++l) d_leaf_scores_out[lb + l] = 0.0f;
        }
        d_rec_tree_rows[q] = 0.0f;
        return;
    }
    float inv_sd = rsqrt((float)d);

    float dot_tree = 0.0f;
    for (int pi = 0; pi < n_p; ++pi) {
        float at = a_tree_in[base_p + pi];
        float hs = hit_sum_in[base_p + pi];
        dot_tree += at * (coeff * hs);
    }

    float d_rec_acc = 0.0f;
    for (int pi = 0; pi < n_p; ++pi) {
        int p_id = p_lo + pi;
        float at = a_tree_in[base_p + pi];
        float hs = hit_sum_in[base_p + pi];
        float dts = at * (coeff * hs - dot_tree);
        d_tree_scores_out[base_p + pi] = dts;
        d_rec_acc += -dts * log(1.0f + (float)(qs - p_id));
        float dts_s = dts * inv_sd;
        for (int k = 0; k < d; ++k) {
            dQ_tree_out[q * d + k] += dts_s * K_tree[p_id * d + k];
        }

        if (hs > 0.0f) {
            int slen = seg_lens[p_id];
            float lsc[64];
            float lmx = -1e30f;
            for (int l = 0; l < slen; ++l) {
                float dot = 0.0f;
                int kb = (p_id * L + l) * d;
                for (int k = 0; k < d; ++k) dot += Q_ptr[q * d + k] * K_leaf[kb + k];
                float v = dot * inv_sd;
                lsc[l] = v;
                if (v > lmx) lmx = v;
            }
            float lsm = 0.0f;
            for (int l = 0; l < slen; ++l) {
                float e = exp(clamp(lsc[l] - lmx, -30.0f, 0.0f));
                lsc[l] = e;
                lsm += e;
            }
            float inv_lsm = 1.0f / fmax(lsm, 1e-12f);
            float scale_w = coeff * at;
            float dot_loc = scale_w * hs;
            int lb = (base_p + pi) * L;
            for (int l = 0; l < slen; ++l) {
                float al = lsc[l] * inv_lsm;
                float da = (seg_toks[p_id * L + l] == y) ? scale_w : 0.0f;
                float dls = al * (da - dot_loc);
                d_leaf_scores_out[lb + l] = dls;
                float dls_s = dls * inv_sd;
                int kb = (p_id * L + l) * d;
                for (int k = 0; k < d; ++k) {
                    dQ_ptr_out[q * d + k] += dls_s * K_leaf[kb + k];
                }
            }
        }
    }
    for (int pi = n_p; pi < max_p; ++pi) d_tree_scores_out[base_p + pi] = 0.0f;
    d_rec_tree_rows[q] = d_rec_acc;
}

// 17. Deterministic zero-atomic K_tree backward: 1 thread per (s, k)
__kernel void mt_ptr_bwd_k_tree(
    const int S, const int d, const int max_p,
    __global const int* seg_doc_p0,
    __global const int* seg_doc_p1,
    __global const int* seg_q_start,
    __global const int* seg_q_end,
    __global const float* Q_tree,
    __global const float* d_tree_scores,
    __global float* dK_tree
) {
    int gid = get_global_id(0);
    if (gid >= S * d) return;
    int k = gid % d;
    int s = gid / d;
    int p0 = seg_doc_p0[s];
    int p1 = seg_doc_p1[s];
    int qs_hi = min(p1, s + max_p + 1);
    float acc = 0.0f;
    for (int qs = s + 1; qs < qs_hi; ++qs) {
        int p_lo = max(p0, qs - max_p);
        int pi = s - p_lo;
        int q0 = seg_q_start[qs];
        int q1 = seg_q_end[qs];
        for (int q = q0; q < q1; ++q) {
            acc += d_tree_scores[q * max_p + pi] * Q_tree[q * d + k];
        }
    }
    dK_tree[gid] = acc * rsqrt((float)d);
}

// 18. Deterministic zero-atomic K_leaf backward: 1 thread per (s, l, k), skips non-hit pairs!
__kernel void mt_ptr_bwd_k_leaf(
    const int S, const int L, const int d, const int max_p,
    __global const int* seg_lens,
    __global const int* seg_doc_p0,
    __global const int* seg_doc_p1,
    __global const int* seg_q_start,
    __global const int* seg_q_end,
    __global const float* Q_ptr,
    __global const float* hit_sum_in,
    __global const float* d_leaf_scores,
    __global float* dK_leaf
) {
    int gid = get_global_id(0);
    if (gid >= S * L * d) return;
    int k = gid % d;
    int sl = gid / d;
    int l = sl % L;
    int s = sl / L;
    if (l >= seg_lens[s]) {
        dK_leaf[gid] = 0.0f;
        return;
    }
    int p0 = seg_doc_p0[s];
    int p1 = seg_doc_p1[s];
    int qs_hi = min(p1, s + max_p + 1);
    float acc = 0.0f;
    for (int qs = s + 1; qs < qs_hi; ++qs) {
        int p_lo = max(p0, qs - max_p);
        int pi = s - p_lo;
        int q0 = seg_q_start[qs];
        int q1 = seg_q_end[qs];
        for (int q = q0; q < q1; ++q) {
            int hp_idx = q * max_p + pi;
            if (hit_sum_in[hp_idx] <= 0.0f) continue;
            acc += d_leaf_scores[hp_idx * L + l] * Q_ptr[q * d + k];
        }
    }
    dK_leaf[gid] = acc * rsqrt((float)d);
}
"""


class MemoryTreeGPUTrainer:
    """Full GPU-resident OpenCL trainer for ``MemoryTreeQKV`` (zero intermediate syncs)."""

    def __init__(self, gpu=None) -> None:
        self.gpu = _load_opencl_accelerator() if gpu is None else gpu
        if self.gpu is None:
            raise RuntimeError("No OpenCL GPU accelerator available")
        self._ocl = self.gpu._ocl
        self._ctx = self.gpu._ctx
        self._queue = self.gpu._queue
        self._prog = self._compile_program(TREE_GPU_KERNELS_SRC)
        self._kernels: Dict[str, ctypes.c_void_p] = {}
        for name in (
            "mt_embed_fwd", "mt_pos_grad_reduce", "mt_emb_grad_reduce",
            "mt_seg_enc_step_fwd", "mt_seg_enc_step_bwd",
            "mt_sal_pool_fwd", "mt_sal_pool_bwd", "mt_w_sal_reduce",
            "mt_cvec_fwd", "mt_cvec_bwd",
            "mt_prev_link_fwd", "mt_prev_link_bwd", "mt_prev_shift_fwd", "mt_prev_shift_bwd",
            "mt_layernorm_fwd", "mt_layernorm_bwd_dx", "mt_layernorm_bwd_gb",
            "mt_gather_q", "mt_scatter_q_overwrite", "mt_scatter_q_add", "mt_deep_bwd_extract_zero",
            "mt_add_bias_tanh_fwd", "mt_add_bias_tanh_res_fwd", "mt_tanh_bwd", "mt_res_bias_add",
            "mt_sec_pool_fwd", "mt_sec_pool_bwd",
            "mt_unified_attn_fwd", "mt_unified_attn_bwd_q",
            "mt_attn_bwd_kv_pass", "mt_attn_bwd_k_sec", "mt_attn_bwd_kv_loc",
            "mt_ptr_fwd_q", "mt_vocab_softmax_ce", "mt_vocab_softmax_ptr_ce", "mt_vocab_softmax_soft_ce", "mt_ptr_bwd_q",
            "mt_ptr_bwd_k_tree", "mt_ptr_bwd_k_leaf",
        ):
            err = ctypes.c_int32(0)
            k = self._ocl.clCreateKernel(self._prog, name.encode("ascii"), ctypes.byref(err))
            if err.value != 0 or not k:
                raise RuntimeError(f"clCreateKernel({name}) failed: {err.value}")
            self._kernels[name] = k

    def _compile_program(self, src: str) -> ctypes.c_void_p:
        src_b = src.encode("utf-8")
        c_src = ctypes.c_char_p(src_b)
        c_len = ctypes.c_size_t(len(src_b))
        err = ctypes.c_int32(0)
        prog = self._ocl.clCreateProgramWithSource(self._ctx, 1, ctypes.byref(c_src), ctypes.byref(c_len), ctypes.byref(err))
        if err.value != 0 or not prog:
            raise RuntimeError(f"clCreateProgramWithSource failed: {err.value}")
        # Query device from context via queue? Use NULL device list to build for all devices in context!
        rc = self._ocl.clBuildProgram(prog, 0, None, b"-cl-mad-enable", None, None)
        if rc != 0:
            # Query first GPU device to print build log
            n_plat = ctypes.c_uint32(0)
            self._ocl.clGetPlatformIDs(0, None, ctypes.byref(n_plat))
            plats = (ctypes.c_void_p * max(n_plat.value, 1))()
            self._ocl.clGetPlatformIDs(n_plat.value, plats, None)
            log_text = ""
            for i in range(n_plat.value):
                n_dev = ctypes.c_uint32(0)
                if self._ocl.clGetDeviceIDs(plats[i], 1 << 2, 0, None, ctypes.byref(n_dev)) == 0 and n_dev.value > 0:
                    devs = (ctypes.c_void_p * n_dev.value)()
                    self._ocl.clGetDeviceIDs(plats[i], 1 << 2, n_dev.value, devs, None)
                    buf = ctypes.create_string_buffer(16384)
                    sz = ctypes.c_size_t(0)
                    self._ocl.clGetProgramBuildInfo(prog, devs[0], CL_PROGRAM_BUILD_LOG, 16384, buf, ctypes.byref(sz))
                    if sz.value > 1:
                        log_text = buf.value.decode("utf-8", "replace")
                        break
            raise RuntimeError(f"OpenCL MemoryTree build failed ({rc}):\n{log_text}")
        return prog

    def _launch_1d(self, kname: str, n_items: int, args: list, *, local_size: int = 64) -> None:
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

    @staticmethod
    def _pack_docs_batch(
        prepared_docs: Sequence[Dict[str, Any]],
        section_size: int,
    ) -> Dict[str, Any]:
        """Pack multiple prepared documents into one contiguous zero-cross-doc batch."""
        max_l = max(int(d["L"]) for d in prepared_docs)
        s_tot = sum(int(d["S"]) for d in prepared_docs)
        n_tot = sum(int(d["N"]) for d in prepared_docs)

        seg_toks = np.zeros((s_tot, max_l), dtype=np.int32)
        seg_lens = np.zeros(s_tot, dtype=np.int32)
        seg_has_prev = np.zeros(s_tot, dtype=np.int32)
        seg_doc_p0 = np.zeros(s_tot, dtype=np.int32)
        seg_doc_p1 = np.zeros(s_tot, dtype=np.int32)
        seg_q_start = np.zeros(s_tot, dtype=np.int32)
        seg_q_end = np.zeros(s_tot, dtype=np.int32)
        seg_to_sec = np.zeros(s_tot, dtype=np.int32)

        q_seg = np.zeros(n_tot, dtype=np.int32)
        q_loc = np.zeros(n_tot, dtype=np.int32)
        q_tgt = np.zeros(n_tot, dtype=np.int32)
        q_doc_p0 = np.zeros(n_tot, dtype=np.int32)

        sec_p_start_list: List[int] = []
        sec_p_end_list: List[int] = []
        doc_p0_arr = np.zeros(len(prepared_docs), dtype=np.int32)
        doc_p1_arr = np.zeros(len(prepared_docs), dtype=np.int32)
        seg_macro_w = np.zeros(s_tot, dtype=np.float32)
        n_valid_tot = max(sum(int(d.get("N_valid", d["N"])) for d in prepared_docs), 1)
        max_s_doc = 1

        s_off = 0
        q_off = 0
        for d_i, d in enumerate(prepared_docs):
            ns = int(d["S"])
            nl = int(d["L"])
            nq = int(d["N"])
            n_val_d = int(d.get("N_valid", nq))
            if ns > max_s_doc:
                max_s_doc = ns
            doc_p0_arr[d_i] = s_off
            doc_p1_arr[d_i] = s_off + ns
            seg_toks[s_off : s_off + ns, :nl] = d["seg_toks"]
            seg_lens[s_off : s_off + ns] = d["seg_lens"]
            if ns > 1:
                seg_has_prev[s_off + 1 : s_off + ns] = 1
                seg_macro_w[s_off + 1 : s_off + ns] = float(n_val_d) / float((ns - 1) * n_valid_tot)
            seg_doc_p0[s_off : s_off + ns] = s_off
            seg_doc_p1[s_off : s_off + ns] = s_off + ns

            for si, (a, b) in enumerate(d["seg_slices"]):
                seg_q_start[s_off + si] = q_off + a
                seg_q_end[s_off + si] = q_off + b

            if section_size > 0:
                m = int(section_size)
                for g_local in range(0, ns, m):
                    g_id = len(sec_p_start_list)
                    p_st = s_off + g_local
                    p_en = s_off + min(g_local + m, ns)
                    sec_p_start_list.append(p_st)
                    sec_p_end_list.append(p_en)
                    seg_to_sec[p_st:p_en] = g_id

            q_seg[q_off : q_off + nq] = d["q_seg"] + s_off
            q_loc[q_off : q_off + nq] = d["q_loc"]
            q_tgt[q_off : q_off + nq] = d["q_tgt"]
            q_doc_p0[q_off : q_off + nq] = s_off

            s_off += ns
            q_off += nq

        # Build deterministic CSR-style index for embedding gradient reduction (zero atomics!)
        flat_toks = seg_toks.reshape(-1)
        valid_sl = np.flatnonzero(
            (np.arange(max_l)[None, :] < seg_lens[:, None]).reshape(-1)
        ).astype(np.int32)
        valid_toks = flat_toks[valid_sl]
        sort_ord = np.argsort(valid_toks, kind="stable")
        sorted_toks = valid_toks[sort_ord]
        occ_sl = valid_sl[sort_ord].astype(np.int32)
        uniq_toks, first_idx = np.unique(sorted_toks, return_index=True)
        tok_offsets = np.append(first_idx.astype(np.int32), np.int32(len(occ_sl)))

        sec_p_start = np.asarray(sec_p_start_list, dtype=np.int32) if sec_p_start_list else np.zeros(1, dtype=np.int32)
        sec_p_end = np.asarray(sec_p_end_list, dtype=np.int32) if sec_p_end_list else np.ones(1, dtype=np.int32)

        return {
            "S": s_tot,
            "L": max_l,
            "N": n_tot,
            "G": len(sec_p_start_list),
            "B": len(prepared_docs),
            "max_S_doc": max_s_doc,
            "doc_p0": doc_p0_arr,
            "doc_p1": doc_p1_arr,
            "seg_macro_w": seg_macro_w,
            "seg_toks": seg_toks,
            "seg_lens": seg_lens,
            "seg_has_prev": seg_has_prev,
            "seg_doc_p0": seg_doc_p0,
            "seg_doc_p1": seg_doc_p1,
            "seg_q_start": seg_q_start,
            "seg_q_end": seg_q_end,
            "seg_to_sec": seg_to_sec,
            "sec_p_start": sec_p_start,
            "sec_p_end": sec_p_end,
            "q_seg": q_seg,
            "q_loc": q_loc,
            "q_tgt": q_tgt,
            "q_doc_p0": q_doc_p0,
            "uniq_toks": uniq_toks.astype(np.int32),
            "tok_offsets": tok_offsets,
            "occ_sl": occ_sl,
        }

    def fit_documents_gpu(
        self,
        model: MemoryTreeQKV,
        docs: Sequence[Sequence[int]],
        *,
        teacher_probs_list: Optional[Sequence[Optional[np.ndarray]]] = None,
        teacher_weights: Optional[Sequence[float]] = None,
        epochs: int = 3,
        docs_per_step: int = 64,
        max_tokens_per_step: int = 0,
        seed: Optional[int] = None,
        cosine_lr: bool = True,
        warmup_steps: int = 0,
        log_every: int = 0,
    ) -> List[float]:
        """Train ``MemoryTreeQKV`` fully resident on OpenCL GPU (float32)."""
        cfg = model.config
        if cfg.enable_pointer and (cfg.pointer_only or cfg.pointer_aux_weight > 0.0):
            raise NotImplementedError("GPU trainer supports standard mixture pointer (pointer_only=False, pointer_aux_weight=0)")
        if cfg.passage_mode != "structured":
            raise NotImplementedError("GPU trainer v1 requires passage_mode='structured'")
        if cfg.chunk_vocab_size > 0:
            raise NotImplementedError("GPU trainer v1 does not support chunk_vocab_size > 0")
        if cfg.coarse_k > 0 or cfg.section_k > 0:
            raise NotImplementedError("GPU trainer v1 requires coarse_k=0 and section_k=0 during training")

        prepared = []
        has_soft = False
        for i, d_toks in enumerate(docs):
            t_prb = None if teacher_probs_list is None else teacher_probs_list[i]
            t_wt = 1.0 if (t_prb is not None and teacher_weights is None) else (0.0 if teacher_weights is None else float(teacher_weights[i]))
            item = model._prepare_document(
                d_toks, teacher_probs=t_prb, teacher_weight=t_wt, lightweight=True,
            )
            if item is not None:
                if item.get("teacher_probs") is not None and item.get("teacher_weight", 0.0) > 0.0:
                    has_soft = True
                prepared.append(item)
        if not prepared:
            return []

        gpu = self.gpu
        vp = ctypes.sizeof(ctypes.c_void_p)
        d = cfg.dim
        h = cfg.num_heads
        dk = d // h
        V = model.vocab_size
        R = cfg.num_hops
        ff = int(model.params["W1_0"].shape[1]) if R > 0 else d
        max_p = cfg.max_prior_passages
        use_local = 1 if cfg.enable_local_attn else 0
        use_prev = 1 if (cfg.enable_local_attn and cfg.include_prev_leaves) else 0
        use_deep = 1 if (cfg.enable_local_attn and cfg.deep_local_layers) else 0
        use_ptr = 1 if cfg.enable_pointer else 0
        use_silu = getattr(cfg, "ff_act", "tanh") == "silu"
        use_topdown = bool(getattr(cfg, "enable_topdown_plan", False))
        macro_pred_w = float(getattr(cfg, "macro_pred_weight", 0.0)) if use_topdown else 0.0
        auto_sec_th = float(getattr(cfg, "auto_section_threshold", 0.0))
        sec_sz = cfg.section_size
        sec_prior = float(cfg.section_prior)

        # Pre-check register limits
        max_l_global = max(int(item["L"]) for item in prepared)
        k_stride_max = max_p + (max_l_global if use_local else 0) + (max_l_global if use_prev else 0) + 1
        if k_stride_max > 160 or dk > 64 or (use_ptr and (max_p > 64 or max_l_global > 64)):
            raise ValueError(f"GPU kernel limit exceeded: k_stride={k_stride_max} (<=160), dk={dk} (<=64), max_p={max_p}, L={max_l_global}")

        step_size = max(int(docs_per_step), 1)
        tok_budget = int(max_tokens_per_step)
        base_seed = int(cfg.seed if seed is None else seed)
        rng = np.random.default_rng(base_seed)
        drop_p = float(cfg.dropout)
        use_dropout = drop_p > 0.0
        drop_inv_keep = float(1.0 / (1.0 - drop_p)) if use_dropout else 1.0
        wu_steps = max(int(warmup_steps), 0)
        if "mt_adamw_clipped" not in self._kernels:
            self._compile_extra_timestep_kernels()

        # Precompute exact per-epoch batches upfront so VRAM allocation is strictly tight
        # (cuts VRAM ~8-10x on heavy-tailed corpora with zero chance of capacity overflow).
        epoch_batches: List[List[List[int]]] = []
        max_S, max_N, max_G, max_SL, max_B = 1, 1, 1, 1, 1
        for _ep in range(epochs):
            order = rng.permutation(len(prepared))
            batches_ep: List[List[int]] = []
            if tok_budget > 0:
                cur: List[int] = []
                cur_n = 0
                for idx_raw in order:
                    idx = int(idx_raw)
                    dn = int(prepared[idx]["N"])
                    if cur and (cur_n + dn > tok_budget or len(cur) >= step_size):
                        batches_ep.append(cur)
                        cur = [idx]
                        cur_n = dn
                    else:
                        cur.append(idx)
                        cur_n += dn
                if cur:
                    batches_ep.append(cur)
            else:
                for st in range(0, len(order), step_size):
                    batches_ep.append([int(i) for i in order[st : st + step_size]])

            for bidx in batches_ep:
                if len(bidx) > max_B:
                    max_B = len(bidx)
                bs = 0
                bn = 0
                bg = 0
                bl = 1
                for idx in bidx:
                    it = prepared[idx]
                    s_i = int(it["S"])
                    bs += s_i
                    bn += int(it["N"])
                    if int(it["L"]) > bl:
                        bl = int(it["L"])
                    if sec_sz > 0:
                        bg += s_i if auto_sec_th > 0.0 else ((s_i + sec_sz - 1) // sec_sz)
                if bs > max_S:
                    max_S = bs
                if bn > max_N:
                    max_N = bn
                if bg > max_G:
                    max_G = bg
                if bs * bl > max_SL:
                    max_SL = bs * bl
            epoch_batches.append(batches_ep)

        # Allocate GPU buffers for all params, grads, Adam m, Adam v
        bufs: List[ctypes.c_void_p] = []

        def _mk_from(arr: np.ndarray) -> ctypes.c_void_p:
            b = gpu.create_buffer_from_array(np.ascontiguousarray(arr, dtype=np.float32))
            bufs.append(b)
            return b

        def _mk_empty(nbytes: int) -> ctypes.c_void_p:
            b = gpu.create_empty_buffer(max(int(nbytes), 4))
            bufs.append(b)
            return b

        p_buf: Dict[str, ctypes.c_void_p] = {}
        g_buf: Dict[str, ctypes.c_void_p] = {}
        m_buf: Dict[str, ctypes.c_void_p] = {}
        v_buf: Dict[str, ctypes.c_void_p] = {}
        p_sizes: Dict[str, int] = {}
        p_is_2d: Dict[str, bool] = {}

        try:
            for name, arr in model.params.items():
                p_buf[name] = _mk_from(arr.astype(np.float32))
                g_buf[name] = _mk_empty(arr.size * 4)
                m_buf[name] = _mk_from(model._m[name].astype(np.float32))
                v_buf[name] = _mk_from(model._v[name].astype(np.float32))
                p_sizes[name] = int(arr.size)
                p_is_2d[name] = bool(arr.ndim >= 2)

            # Int index staging buffers
            b_seg_toks = _mk_empty(max_SL * 4)
            b_seg_lens = _mk_empty(max_S * 4)
            b_seg_has_prev = _mk_empty(max_S * 4)
            b_seg_doc_p0 = _mk_empty(max_S * 4)
            b_seg_doc_p1 = _mk_empty(max_S * 4)
            b_seg_q_start = _mk_empty(max_S * 4)
            b_seg_q_end = _mk_empty(max_S * 4)
            b_seg_to_sec = _mk_empty(max_S * 4)
            b_sec_p_start = _mk_empty(max_G * 4)
            b_sec_p_end = _mk_empty(max_G * 4)
            b_q_seg = _mk_empty(max_N * 4)
            b_q_loc = _mk_empty(max_N * 4)
            b_q_tgt = _mk_empty(max_N * 4)
            b_q_doc_p0 = _mk_empty(max_N * 4)
            b_uniq_toks = _mk_empty(V * 4)
            b_tok_offsets = _mk_empty((V + 1) * 4)
            b_occ_sl = _mk_empty(max_SL * 4)
            b_doc_p0 = _mk_empty(max_B * 4)
            b_doc_p1 = _mk_empty(max_B * 4)
            b_seg_macro_w = _mk_empty(max_S * 4)

            # Active Top-Down Macro Planner buffers (allocated only when enable_topdown_plan=True)
            if use_topdown:
                b_cx_u = _mk_empty(max_S * d * 4)
                b_cx_g = _mk_empty(max_S * d * 4)
                b_mp_h_cur = _mk_empty(max_B * d * 4)
                b_mp_hu = _mk_empty(max_B * d * 4)
                b_mp_hg = _mk_empty(max_B * d * 4)
                b_p_macro = _mk_empty(max_S * d * 4)
                b_u_mp = _mk_empty(max_S * d * 4)
                b_g_mp = _mk_empty(max_S * d * 4)
                b_plan_raw = _mk_empty(max_S * d * 4)
                b_plan_vec = _mk_empty(max_S * d * 4)
                b_plan_xhat = _mk_empty(max_S * d * 4)
                b_plan_istd = _mk_empty(max_S * 4)
                b_s_init_td = _mk_empty(max_N * d * 4)
                b_plan_q = _mk_empty(max_N * d * 4)
                b_u_td_pre = _mk_empty(max_N * d * 4)
                b_g_td_pre = _mk_empty(max_N * d * 4)
                b_u_td = _mk_empty(max_N * d * 4)
                b_g_td = _mk_empty(max_N * d * 4)
                b_dplan_q = _mk_empty(max_N * d * 4)
                b_da_td = _mk_empty(max_N * d * 4)
                b_dz_td = _mk_empty(max_N * d * 4)
                b_dplan_vec = _mk_empty(max_S * d * 4)
                b_dplan_raw = _mk_empty(max_S * d * 4)
                b_dp_macro = _mk_empty(max_S * d * 4)
                b_dpre_mp_u = _mk_empty(max_B * d * 4)
                b_dpre_mp_g = _mk_empty(max_B * d * 4)
                b_x_prev_b = _mk_empty(max_B * d * 4)
                b_h_prev_b = _mk_empty(max_B * d * 4)
                b_dh_mp_next = _mk_empty(max_B * d * 4)
                b_macro_losses = _mk_empty(max_S * 4)
                macro_losses_host = np.empty(max_S, dtype=np.float32)
            else:
                b_plan_vec = _mk_empty(4)

            # Segment encoder & passage buffers
            b_x_emb = _mk_empty(max_SL * d * 4)
            b_dx_emb = _mk_empty(max_SL * d * 4)
            b_xe_u = _mk_empty(max_SL * d * 4)
            b_xe_g = _mk_empty(max_SL * d * 4)
            b_h_all = _mk_empty(max_SL * d * 4)
            b_u_all = _mk_empty(max_SL * d * 4)
            b_g_all = _mk_empty(max_SL * d * 4)
            b_h_cur_s = _mk_empty(max_S * d * 4)
            b_h_prev_s = _mk_empty(max_S * d * 4)
            b_hu_t = _mk_empty(max_S * d * 4)
            b_hg_t = _mk_empty(max_S * d * 4)
            b_dh_all = _mk_empty(max_SL * d * 4)
            b_dh_next_s = _mk_empty(max_S * d * 4)
            b_dh_prev_d = _mk_empty(max_S * d * 4)
            b_dpre_u_t = _mk_empty(max_S * d * 4)
            b_dpre_g_t = _mk_empty(max_S * d * 4)

            b_sal_alpha = _mk_empty(max_SL * 4)
            b_sal_pool = _mk_empty(max_S * d * 4)
            b_dsal_pool = _mk_empty(max_S * d * 4)
            b_dsal_logits = _mk_empty(max_SL * 4)
            b_c_pre = _mk_empty(max_S * d * 4)
            b_c_nonlin = _mk_empty(max_S * d * 4)
            b_c_raw = _mk_empty(max_S * d * 4)
            b_dc_raw = _mk_empty(max_S * d * 4)
            b_dc_pre = _mk_empty(max_S * d * 4)

            b_c_prev = _mk_empty(max_S * d * 4)
            b_u_prev_pre = _mk_empty(max_S * d * 4)
            b_g_prev_pre = _mk_empty(max_S * d * 4)
            b_u_prev = _mk_empty(max_S * d * 4)
            b_g_prev = _mk_empty(max_S * d * 4)
            b_c_linked = _mk_empty(max_S * d * 4)
            b_dc_linked = _mk_empty(max_S * d * 4)
            b_da_prev = _mk_empty(max_S * d * 4)
            b_dz_prev = _mk_empty(max_S * d * 4)
            b_dc_prev = _mk_empty(max_S * d * 4)

            b_c_mat = _mk_empty(max_S * d * 4)
            b_c_xhat = _mk_empty(max_S * d * 4)
            b_c_istd = _mk_empty(max_S * 4)
            b_dc_mat = _mk_empty(max_S * d * 4)

            # Section buffers
            b_sec_alpha = _mk_empty(max_S * 4)
            b_sec_pool = _mk_empty(max_G * d * 4)
            b_sec_sum = _mk_empty(max_G * d * 4)
            b_sec_pre = _mk_empty(max_G * d * 4)
            b_sec_nl = _mk_empty(max_G * d * 4)
            b_sec_raw = _mk_empty(max_G * d * 4)
            b_sec_mat = _mk_empty(max_G * d * 4)
            b_sec_xhat = _mk_empty(max_G * d * 4)
            b_sec_istd = _mk_empty(max_G * 4)
            b_dsec_mat = _mk_empty(max_G * d * 4)
            b_dsec_raw = _mk_empty(max_G * d * 4)
            b_dsec_pre = _mk_empty(max_G * d * 4)
            b_dsec_pool = _mk_empty(max_G * d * 4)
            b_dsec_sal_logits = _mk_empty(max_S * 4)

            # Per-hop saved activations (for clean exact backward)
            b_s_states = [_mk_empty(max_N * d * 4) for _ in range(R + 1)]
            b_h_layers = [_mk_empty(max_SL * d * 4) for _ in range(R)] if use_deep else []
            b_ln1_out = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_ln1_xhat = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_ln1_istd = [_mk_empty(max_N * 4) for _ in range(R)]
            b_Q_hop = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_K_pass_hop = [_mk_empty(max_S * d * 4) for _ in range(R)]
            b_V_pass_hop = [_mk_empty(max_S * d * 4) for _ in range(R)]
            b_K_sec_hop = [_mk_empty(max_G * d * 4) for _ in range(R)]
            b_K_loc_hop = [_mk_empty(max_SL * d * 4) for _ in range(R)] if use_local else []
            b_V_loc_hop = [_mk_empty(max_SL * d * 4) for _ in range(R)] if use_local else []
            b_M_hop = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_attn_hop = [_mk_empty(max_N * h * k_stride_max * 4) for _ in range(R)]
            b_ln2_out = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_ln2_xhat = [_mk_empty(max_N * d * 4) for _ in range(R)]
            b_ln2_istd = [_mk_empty(max_N * 4) for _ in range(R)]
            b_ff_h_hop = [_mk_empty(max_N * ff * 4) for _ in range(R)]
            b_ff_pre_hop = [_mk_empty(max_N * ff * 4) for _ in range(R)] if use_silu else []

            # Shared backward scratch buffers
            b_s_mid = _mk_empty(max_N * d * 4)
            b_u_hop = _mk_empty(max_N * d * 4)
            b_ff_pre = _mk_empty(max_N * ff * 4)
            b_ff_out = _mk_empty(max_N * d * 4)
            b_s_out = _mk_empty(max_N * d * 4)
            b_s_out_xhat = _mk_empty(max_N * d * 4)
            b_s_out_istd = _mk_empty(max_N * 4)
            b_logits = _mk_empty(max_N * V * 4)
            b_row_losses = _mk_empty(max_N * 4)

            b_ds = _mk_empty(max_N * d * 4)
            b_ds_tmp = _mk_empty(max_N * d * 4)
            b_ds_mid = _mk_empty(max_N * d * 4)
            b_dff_h = _mk_empty(max_N * ff * 4)
            b_dff_pre = _mk_empty(max_N * ff * 4)
            b_dM = _mk_empty(max_N * d * 4)
            b_dQ = _mk_empty(max_N * d * 4)
            b_d_scores = _mk_empty(max_N * h * k_stride_max * 4)
            b_dK_pass = _mk_empty(max_S * d * 4)
            b_dV_pass = _mk_empty(max_S * d * 4)
            b_dK_sec = _mk_empty(max_G * d * 4)
            b_dK_loc = _mk_empty(max_SL * d * 4) if use_local else _mk_empty(4)
            b_dV_loc = _mk_empty(max_SL * d * 4) if use_local else _mk_empty(4)
            b_dh_cur = _mk_empty(max_SL * d * 4) if use_deep else _mk_empty(4)
            b_d_rec_rows = _mk_empty(max_N * h * 4)
            b_d_loc_rec_rows = _mk_empty(max_N * h * 4)
            b_d_null_rows = _mk_empty(max_N * h * 4)

            # Leaf-pointer buffers (only allocated when enable_pointer=True)
            if use_ptr:
                b_Q_tree = _mk_empty(max_N * d * 4)
                b_K_tree = _mk_empty(max_S * d * 4)
                b_Q_ptr = _mk_empty(max_N * d * 4)
                b_K_leaf = _mk_empty(max_SL * d * 4)
                b_a_tree = _mk_empty(max_N * max_p * 4)
                b_hit_sum = _mk_empty(max_N * max_p * 4)
                b_p_copy_y = _mk_empty(max_N * 4)
                b_ptr_gate = _mk_empty(max_N * 4)
                b_d_gate_raw = _mk_empty(max_N * 4)
                b_coeff_ptr = _mk_empty(max_N * 4)
                b_d_tree_scores = _mk_empty(max_N * max_p * 4)
                b_d_leaf_scores = _mk_empty(max_N * max_p * max_l_global * 4)
                b_dQ_tree = _mk_empty(max_N * d * 4)
                b_dK_tree = _mk_empty(max_S * d * 4)
                b_dQ_ptr = _mk_empty(max_N * d * 4)
                b_dK_leaf = _mk_empty(max_SL * d * 4)
                b_d_rec_tree_rows = _mk_empty(max_N * 4)

            if has_soft:
                b_soft_w = _mk_empty(max_N * 4)
                b_teacher_probs = _mk_empty(max_N * V * 4)
                soft_w_host = np.empty(max_N, dtype=np.float32)
                teacher_host = np.empty((max_N, V), dtype=np.float32)
                if not use_ptr:
                    b_p_copy_y = _mk_empty(4)
                    b_ptr_gate = _mk_empty(4)
                    b_d_gate_raw = _mk_empty(4)
                    b_coeff_ptr = _mk_empty(4)

            row_losses_host = np.empty(max_N, dtype=np.float32)

            # Global L2 gradient-norm reduction buffers (zero host sync!)
            p_norm_groups: Dict[str, Tuple[int, int]] = {}
            total_norm_slots = 0
            for name, sz in p_sizes.items():
                ng = max(1, min(32, (sz + 4095) // 4096))
                p_norm_groups[name] = (total_norm_slots, ng)
                total_norm_slots += ng
            b_grad_sq = _mk_empty(max(total_norm_slots, 1) * 4)
            b_clip_scale = _mk_empty(4)

            history: List[float] = []
            total_steps_est = max(sum(len(b) for b in epoch_batches), 1)
            step_global = 0

            for ep in range(epochs):
                if cosine_lr and epochs > 1:
                    ep_lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * ep / float(epochs - 1)))
                else:
                    ep_lr_scale = 1.0
                ep_losses: List[float] = []

                for bidx in epoch_batches[ep]:
                    if wu_steps > 0:
                        if step_global < wu_steps:
                            lr_scale = float(step_global + 1) / float(wu_steps)
                        elif cosine_lr:
                            rem = max(total_steps_est - wu_steps - 1, 1)
                            frac = min(float(step_global - wu_steps) / float(rem), 1.0)
                            lr_scale = 0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * frac))
                        else:
                            lr_scale = 1.0
                    else:
                        lr_scale = ep_lr_scale
                    drop_step_seed = ((base_seed * 2654435761 + step_global * 2246822519 + 1) & 0xFFFFFFFF)
                    bdocs = [prepared[i] for i in bidx]
                    pack = self._pack_docs_batch(bdocs, sec_sz)
                    S, L, N, G = pack["S"], pack["L"], pack["N"], pack["G"]
                    B_docs = int(pack["B"])
                    max_S_doc = int(pack["max_S_doc"])
                    SL = S * L
                    if sec_sz > 0 and auto_sec_th > 0.0:
                        G = S
                    if S > max_S or N > max_N or G > max_G:
                        raise RuntimeError(f"Batch exceeded preallocated capacity: S={S}/{max_S}, N={N}/{max_N}, G={G}/{max_G}")
                    K_stride = max_p + (L if use_local else 0) + (L if use_prev else 0) + 1

                    # Upload tiny index arrays (~25 KB)
                    gpu.write_buffer(b_seg_toks, pack["seg_toks"])
                    gpu.write_buffer(b_seg_lens, pack["seg_lens"])
                    gpu.write_buffer(b_seg_has_prev, pack["seg_has_prev"])
                    gpu.write_buffer(b_seg_doc_p0, pack["seg_doc_p0"])
                    gpu.write_buffer(b_seg_doc_p1, pack["seg_doc_p1"])
                    gpu.write_buffer(b_seg_q_start, pack["seg_q_start"])
                    gpu.write_buffer(b_seg_q_end, pack["seg_q_end"])
                    if sec_sz > 0 and auto_sec_th <= 0.0:
                        gpu.write_buffer(b_seg_to_sec, pack["seg_to_sec"])
                        if G > 0:
                            gpu.write_buffer(b_sec_p_start, pack["sec_p_start"])
                            gpu.write_buffer(b_sec_p_end, pack["sec_p_end"])
                    gpu.write_buffer(b_doc_p0, pack["doc_p0"])
                    gpu.write_buffer(b_doc_p1, pack["doc_p1"])
                    if use_topdown and macro_pred_w > 0.0:
                        gpu.write_buffer(b_seg_macro_w, pack["seg_macro_w"])
                    gpu.write_buffer(b_q_seg, pack["q_seg"])
                    gpu.write_buffer(b_q_loc, pack["q_loc"])
                    gpu.write_buffer(b_q_tgt, pack["q_tgt"])
                    gpu.write_buffer(b_q_doc_p0, pack["q_doc_p0"])
                    n_uniq = len(pack["uniq_toks"])
                    gpu.write_buffer(b_uniq_toks, pack["uniq_toks"])
                    gpu.write_buffer(b_tok_offsets, pack["tok_offsets"])
                    gpu.write_buffer(b_occ_sl, pack["occ_sl"])

                    # Zero all gradient buffers on GPU
                    for name in g_buf:
                        gpu.launch_zero_buf(p_sizes[name], g_buf[name])

                    # ================= FORWARD =================
                    # 1. Embed + segment gated encoder
                    self._launch_1d("mt_embed_fwd", SL * d, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_seg_toks), vp), (ctypes.c_void_p(b_seg_lens), vp),
                        (ctypes.c_void_p(p_buf["E"]), vp), (ctypes.c_void_p(p_buf["P_pos"]), vp),
                        (ctypes.c_void_p(b_x_emb), vp),
                    ])
                    gpu.launch_sgemm(SL, d, d, b_x_emb, p_buf["W_ue"], b_xe_u)
                    self._add_row_bias(SL, d, b_xe_u, p_buf["b_u"])
                    gpu.launch_sgemm(SL, d, d, b_x_emb, p_buf["W_ge"], b_xe_g)
                    self._add_row_bias(SL, d, b_xe_g, p_buf["b_g"])

                    gpu.launch_zero_buf(S * d, b_h_cur_s)
                    for t in range(L):
                        # Swap h_prev_s <- h_cur_s
                        b_h_prev_s, b_h_cur_s = b_h_cur_s, b_h_prev_s
                        if t == 0:
                            gpu.launch_zero_buf(S * d, b_hu_t)
                            gpu.launch_zero_buf(S * d, b_hg_t)
                        else:
                            gpu.launch_sgemm(S, d, d, b_h_prev_s, p_buf["W_uh"], b_hu_t)
                            gpu.launch_sgemm(S, d, d, b_h_prev_s, p_buf["W_gh"], b_hg_t)
                        self._launch_1d("mt_seg_enc_step_fwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(t), 4),
                            (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_x_emb), vp),
                            (ctypes.c_void_p(b_xe_u), vp), (ctypes.c_void_p(b_xe_g), vp),
                            (ctypes.c_void_p(b_hu_t), vp), (ctypes.c_void_p(b_hg_t), vp),
                            (ctypes.c_void_p(b_h_prev_s), vp), (ctypes.c_void_p(b_h_cur_s), vp),
                            (ctypes.c_void_p(b_h_all), vp), (ctypes.c_void_p(b_u_all), vp), (ctypes.c_void_p(b_g_all), vp),
                        ])
                    # b_h_cur_s now holds h_end (S, d)

                    # 2. Structured passage pooling
                    self._launch_groups("mt_sal_pool_fwd", S, 64, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_h_all), vp),
                        (ctypes.c_void_p(p_buf["w_sal"]), vp), (ctypes.c_void_p(b_sal_alpha), vp),
                        (ctypes.c_void_p(b_sal_pool), vp),
                    ])
                    gpu.launch_sgemm(S, d, d, b_h_cur_s, p_buf["W_cend"], b_c_pre)
                    gpu.launch_sgemm(S, d, d, b_sal_pool, p_buf["W_csal"], b_c_pre, beta=1.0)
                    self._launch_1d("mt_cvec_fwd", S * d, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_h_cur_s), vp), (ctypes.c_void_p(b_sal_pool), vp),
                        (ctypes.c_void_p(b_c_pre), vp), (ctypes.c_void_p(p_buf["b_c"]), vp),
                        (ctypes.c_void_p(b_c_nonlin), vp), (ctypes.c_void_p(b_c_raw), vp),
                    ])

                    # 3. Optional prev_link
                    if cfg.enable_prev_link:
                        self._launch_1d("mt_prev_shift_fwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_c_raw), vp),
                            (ctypes.c_void_p(b_c_prev), vp),
                        ])
                        gpu.launch_sgemm(S, d, d, b_c_prev, p_buf["W_prev_u"], b_u_prev_pre)
                        gpu.launch_sgemm(S, d, d, b_c_raw, p_buf["W_prev_gc"], b_g_prev_pre)
                        gpu.launch_sgemm(S, d, d, b_c_prev, p_buf["W_prev_gp"], b_g_prev_pre, beta=1.0)
                        self._launch_1d("mt_prev_link_fwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_c_raw), vp),
                            (ctypes.c_void_p(b_u_prev_pre), vp), (ctypes.c_void_p(p_buf["b_prev_u"]), vp),
                            (ctypes.c_void_p(b_g_prev_pre), vp), (ctypes.c_void_p(p_buf["b_prev_g"]), vp),
                            (ctypes.c_void_p(b_u_prev), vp), (ctypes.c_void_p(b_g_prev), vp),
                            (ctypes.c_void_p(b_c_linked), vp),
                        ])
                        c_ln_in = b_c_linked
                    else:
                        c_ln_in = b_c_raw

                    self._launch_groups("mt_layernorm_fwd", S, 64, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(c_ln_in), vp), (ctypes.c_void_p(p_buf["ln_c_g"]), vp),
                        (ctypes.c_void_p(p_buf["ln_c_b"]), vp), (ctypes.c_void_p(b_c_mat), vp),
                        (ctypes.c_void_p(b_c_xhat), vp), (ctypes.c_void_p(b_c_istd), vp),
                    ])

                    # 3b. Optional strictly causal Active Level-2 Macro Planner
                    if use_topdown:
                        gpu.launch_zero_buf(S * d, b_p_macro)
                        gpu.launch_zero_buf(S * d, b_u_mp)
                        gpu.launch_zero_buf(S * d, b_g_mp)
                        gpu.launch_zero_buf(B_docs * d, b_mp_h_cur)
                        if max_S_doc > 1:
                            gpu.launch_sgemm(S, d, d, b_c_mat, p_buf["W_mp_x"], b_cx_u)
                            self._add_row_bias(S, d, b_cx_u, p_buf["b_mp_u"])
                            gpu.launch_sgemm(S, d, d, b_c_mat, p_buf["W_mg_x"], b_cx_g)
                            self._add_row_bias(S, d, b_cx_g, p_buf["b_mg"])
                            for p_step in range(1, max_S_doc):
                                if p_step == 1:
                                    gpu.launch_zero_buf(B_docs * d, b_mp_hu)
                                    gpu.launch_zero_buf(B_docs * d, b_mp_hg)
                                else:
                                    gpu.launch_sgemm(B_docs, d, d, b_mp_h_cur, p_buf["W_mp_h"], b_mp_hu)
                                    gpu.launch_sgemm(B_docs, d, d, b_mp_h_cur, p_buf["W_mg_h"], b_mp_hg)
                                self._launch_1d("mt_macro_step_fwd", B_docs * d, [
                                    (ctypes.c_int32(B_docs), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(p_step), 4),
                                    (ctypes.c_void_p(b_doc_p0), vp), (ctypes.c_void_p(b_doc_p1), vp),
                                    (ctypes.c_void_p(b_c_mat), vp), (ctypes.c_void_p(b_cx_u), vp), (ctypes.c_void_p(b_cx_g), vp),
                                    (ctypes.c_void_p(b_mp_hu), vp), (ctypes.c_void_p(b_mp_hg), vp),
                                    (ctypes.c_void_p(b_mp_h_cur), vp), (ctypes.c_void_p(b_p_macro), vp),
                                    (ctypes.c_void_p(b_u_mp), vp), (ctypes.c_void_p(b_g_mp), vp),
                                ])
                        gpu.launch_sgemm(S, d, d, b_p_macro, p_buf["W_plan"], b_plan_raw)
                        self._add_row_bias(S, d, b_plan_raw, p_buf["b_plan"])
                        self._launch_groups("mt_layernorm_fwd", S, 64, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_plan_raw), vp), (ctypes.c_void_p(p_buf["ln_plan_g"]), vp),
                            (ctypes.c_void_p(p_buf["ln_plan_b"]), vp), (ctypes.c_void_p(b_plan_vec), vp),
                            (ctypes.c_void_p(b_plan_xhat), vp), (ctypes.c_void_p(b_plan_istd), vp),
                        ])
                        self._launch_1d("mt_zero_first_seg", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_plan_vec), vp),
                        ])

                    # 4. Optional Level-2 Sections (fixed M or autonomous surprise-driven stages!)
                    if sec_sz > 0 and G > 0:
                        if auto_sec_th > 0.0:
                            self._launch_1d("mt_auto_section_partition", B_docs, [
                                (ctypes.c_int32(B_docs), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_int32(sec_sz), 4), (ctypes.c_float(auto_sec_th), 4),
                                (ctypes.c_int32(1 if use_topdown else 0), 4),
                                (ctypes.c_void_p(b_doc_p0), vp), (ctypes.c_void_p(b_doc_p1), vp),
                                (ctypes.c_void_p(b_c_mat), vp), (ctypes.c_void_p(b_plan_vec), vp),
                                (ctypes.c_void_p(b_seg_to_sec), vp), (ctypes.c_void_p(b_sec_p_start), vp),
                                (ctypes.c_void_p(b_sec_p_end), vp),
                            ])
                        self._launch_groups("mt_sec_pool_fwd", G, 64, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_sec_p_start), vp), (ctypes.c_void_p(b_sec_p_end), vp),
                            (ctypes.c_void_p(b_c_mat), vp), (ctypes.c_void_p(p_buf["w_sec_sal"]), vp),
                            (ctypes.c_void_p(b_sec_alpha), vp), (ctypes.c_void_p(b_sec_pool), vp),
                            (ctypes.c_void_p(b_sec_sum), vp),
                        ])
                        gpu.launch_sgemm(G, d, d, b_sec_pool, p_buf["W_sec"], b_sec_pre)
                        self._launch_1d("mt_add_bias_tanh_res_fwd", G * d, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_sec_pre), vp), (ctypes.c_void_p(p_buf["b_sec"]), vp),
                            (ctypes.c_void_p(b_sec_sum), vp), (ctypes.c_void_p(b_sec_nl), vp),
                            (ctypes.c_void_p(b_sec_raw), vp),
                        ])
                        self._launch_groups("mt_layernorm_fwd", G, 64, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_sec_raw), vp), (ctypes.c_void_p(p_buf["ln_sec_g"]), vp),
                            (ctypes.c_void_p(p_buf["ln_sec_b"]), vp), (ctypes.c_void_p(b_sec_mat), vp),
                            (ctypes.c_void_p(b_sec_xhat), vp), (ctypes.c_void_p(b_sec_istd), vp),
                        ])

                    # 5. Gather initial query states (+ optional Top-Down Gated State Anchor!)
                    self._launch_1d("mt_gather_q", N * d, [
                        (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                        (ctypes.c_void_p(b_h_all), vp),
                        (ctypes.c_void_p(b_s_init_td if use_topdown else b_s_states[0]), vp),
                    ])
                    if use_topdown:
                        self._launch_1d("mt_gather_plan_q", N * d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_plan_vec), vp),
                            (ctypes.c_void_p(b_plan_q), vp),
                        ])
                        gpu.launch_sgemm(N, d, d, b_plan_q, p_buf["W_td_s"], b_u_td_pre)
                        gpu.launch_sgemm(N, d, d, b_s_init_td, p_buf["W_td_gs"], b_g_td_pre)
                        gpu.launch_sgemm(N, d, d, b_plan_q, p_buf["W_td_gp"], b_g_td_pre, beta=1.0)
                        self._launch_1d("mt_td_anchor_fwd", N * d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_s_init_td), vp),
                            (ctypes.c_void_p(b_u_td_pre), vp), (ctypes.c_void_p(p_buf["b_td_s"]), vp),
                            (ctypes.c_void_p(b_g_td_pre), vp), (ctypes.c_void_p(p_buf["b_td_g"]), vp),
                            (ctypes.c_void_p(b_u_td), vp), (ctypes.c_void_p(b_g_td), vp),
                            (ctypes.c_void_p(b_s_states[0]), vp),
                        ])
                    if use_deep:
                        self._copy_buf(SL * d, b_h_all, b_h_layers[0])

                    # 6. Multi-hop QKV + FFN
                    for r in range(R):
                        wk_name = f"Wq_{r}" if cfg.symmetric_qk else ("Wk_tree" if cfg.shared_tree_kv else f"Wk_{r}")
                        wv_name = "Wv_tree" if cfg.shared_tree_kv else f"Wv_{r}"
                        self._launch_groups("mt_layernorm_fwd", N, 64, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_s_states[r]), vp), (ctypes.c_void_p(p_buf[f"ln1_g_{r}"]), vp),
                            (ctypes.c_void_p(p_buf[f"ln1_b_{r}"]), vp), (ctypes.c_void_p(b_ln1_out[r]), vp),
                            (ctypes.c_void_p(b_ln1_xhat[r]), vp), (ctypes.c_void_p(b_ln1_istd[r]), vp),
                        ])
                        gpu.launch_sgemm(N, d, d, b_ln1_out[r], p_buf[f"Wq_{r}"], b_Q_hop[r])
                        if use_topdown:
                            gpu.launch_sgemm(N, d, d, b_plan_q, p_buf[f"W_td_q_{r}"], b_Q_hop[r], beta=1.0)
                        gpu.launch_sgemm(S, d, d, b_c_mat, p_buf[wk_name], b_K_pass_hop[r])
                        gpu.launch_sgemm(S, d, d, b_c_mat, p_buf[wv_name], b_V_pass_hop[r])
                        if sec_sz > 0 and G > 0:
                            gpu.launch_sgemm(G, d, d, b_sec_mat, p_buf[wk_name], b_K_sec_hop[r])
                        if use_local:
                            h_in_r = b_h_layers[r] if use_deep else b_h_all
                            gpu.launch_sgemm(SL, d, d, h_in_r, p_buf[wk_name], b_K_loc_hop[r])
                            gpu.launch_sgemm(SL, d, d, h_in_r, p_buf[wv_name], b_V_loc_hop[r])

                        self._launch_1d("mt_unified_attn_fwd", N * h, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(h), 4), (ctypes.c_int32(dk), 4),
                            (ctypes.c_int32(L), 4), (ctypes.c_int32(max_p), 4),
                            (ctypes.c_int32(use_local), 4), (ctypes.c_int32(use_prev), 4),
                            (ctypes.c_int32(sec_sz), 4), (ctypes.c_float(sec_prior), 4), (ctypes.c_int32(K_stride), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                            (ctypes.c_void_p(b_q_doc_p0), vp), (ctypes.c_void_p(b_seg_lens), vp),
                            (ctypes.c_void_p(b_seg_to_sec), vp), (ctypes.c_void_p(b_sec_p_end), vp),
                            (ctypes.c_void_p(b_Q_hop[r]), vp), (ctypes.c_void_p(b_K_pass_hop[r]), vp),
                            (ctypes.c_void_p(b_V_pass_hop[r]), vp), (ctypes.c_void_p(b_K_sec_hop[r]), vp),
                            (ctypes.c_void_p(b_K_loc_hop[r] if use_local else b_K_pass_hop[r]), vp),
                            (ctypes.c_void_p(b_V_loc_hop[r] if use_local else b_V_pass_hop[r]), vp),
                            (ctypes.c_void_p(p_buf[f"rec_{r}"]), vp),
                            (ctypes.c_void_p(p_buf[f"loc_rec_{r}"] if use_local else p_buf[f"rec_{r}"]), vp),
                            (ctypes.c_void_p(p_buf[f"null_{r}"]), vp),
                            (ctypes.c_void_p(b_M_hop[r]), vp), (ctypes.c_void_p(b_attn_hop[r]), vp),
                        ])

                        gpu.launch_sgemm(N, d, d, b_M_hop[r], p_buf[f"Wo_{r}"], b_u_hop)
                        if use_dropout:
                            seed_a = (drop_step_seed ^ ((r * 2 + 1) * 0x9E3779B9)) & 0xFFFFFFFF
                            self._launch_1d("mt_dropout_res_bias_add", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_uint32(seed_a), 4),
                                (ctypes.c_float(drop_p), 4), (ctypes.c_float(drop_inv_keep), 4),
                                (ctypes.c_void_p(b_s_states[r]), vp), (ctypes.c_void_p(b_u_hop), vp),
                                (ctypes.c_void_p(p_buf[f"bo_{r}"]), vp), (ctypes.c_void_p(b_s_mid), vp),
                            ])
                        else:
                            self._launch_1d("mt_res_bias_add", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_void_p(b_s_states[r]), vp), (ctypes.c_void_p(b_u_hop), vp),
                                (ctypes.c_void_p(p_buf[f"bo_{r}"]), vp), (ctypes.c_void_p(b_s_mid), vp),
                            ])
                        self._launch_groups("mt_layernorm_fwd", N, 64, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_s_mid), vp), (ctypes.c_void_p(p_buf[f"ln2_g_{r}"]), vp),
                            (ctypes.c_void_p(p_buf[f"ln2_b_{r}"]), vp), (ctypes.c_void_p(b_ln2_out[r]), vp),
                            (ctypes.c_void_p(b_ln2_xhat[r]), vp), (ctypes.c_void_p(b_ln2_istd[r]), vp),
                        ])
                        gpu.launch_sgemm(N, ff, d, b_ln2_out[r], p_buf[f"W1_{r}"], b_ff_pre)
                        if use_silu:
                            self._launch_1d("mt_add_bias_silu_fwd", N * ff, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(ff), 4),
                                (ctypes.c_void_p(b_ff_pre), vp), (ctypes.c_void_p(p_buf[f"b1_{r}"]), vp),
                                (ctypes.c_void_p(b_ff_pre_hop[r]), vp), (ctypes.c_void_p(b_ff_h_hop[r]), vp),
                            ])
                        else:
                            self._launch_1d("mt_add_bias_tanh_fwd", N * ff, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(ff), 4),
                                (ctypes.c_void_p(b_ff_pre), vp), (ctypes.c_void_p(p_buf[f"b1_{r}"]), vp),
                                (ctypes.c_void_p(b_ff_h_hop[r]), vp),
                            ])
                        gpu.launch_sgemm(N, d, ff, b_ff_h_hop[r], p_buf[f"W2_{r}"], b_ff_out)
                        if use_dropout:
                            seed_f = (drop_step_seed ^ ((r * 2 + 2) * 0x9E3779B9)) & 0xFFFFFFFF
                            self._launch_1d("mt_dropout_res_bias_add", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_uint32(seed_f), 4),
                                (ctypes.c_float(drop_p), 4), (ctypes.c_float(drop_inv_keep), 4),
                                (ctypes.c_void_p(b_s_mid), vp), (ctypes.c_void_p(b_ff_out), vp),
                                (ctypes.c_void_p(p_buf[f"b2_{r}"]), vp), (ctypes.c_void_p(b_s_states[r + 1]), vp),
                            ])
                        else:
                            self._launch_1d("mt_res_bias_add", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_void_p(b_s_mid), vp), (ctypes.c_void_p(b_ff_out), vp),
                                (ctypes.c_void_p(p_buf[f"b2_{r}"]), vp), (ctypes.c_void_p(b_s_states[r + 1]), vp),
                            ])
                        if use_deep and (r + 1 < R):
                            self._copy_buf(SL * d, b_h_layers[r], b_h_layers[r + 1])
                            self._launch_1d("mt_scatter_q_overwrite", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                                (ctypes.c_void_p(b_s_states[r + 1]), vp), (ctypes.c_void_p(b_h_layers[r + 1]), vp),
                            ])

                    # 7. Final readout + fused GPU Softmax CE (+ optional 2-level tree leaf pointer!)
                    self._launch_groups("mt_layernorm_fwd", N, 64, [
                        (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_s_states[R]), vp), (ctypes.c_void_p(p_buf["ln_out_g"]), vp),
                        (ctypes.c_void_p(p_buf["ln_out_b"]), vp), (ctypes.c_void_p(b_s_out), vp),
                        (ctypes.c_void_p(b_s_out_xhat), vp), (ctypes.c_void_p(b_s_out_istd), vp),
                    ])
                    gpu.launch_sgemm(N, V, d, b_s_out, p_buf["W_out"], b_logits)

                    gpu.launch_zero_buf(S * d, b_dc_mat)
                    gpu.launch_zero_buf(SL * d, b_dh_all)
                    if sec_sz > 0 and G > 0:
                        gpu.launch_zero_buf(G * d, b_dsec_mat)
                    if use_deep:
                        gpu.launch_zero_buf(SL * d, b_dh_cur)
                    if use_topdown:
                        gpu.launch_zero_buf(N * d, b_dplan_q)

                    if use_ptr:
                        wk_tp_name = "Wq_tree" if cfg.symmetric_qk else "Wk_tree_ptr"
                        gpu.launch_sgemm(N, d, d, b_s_out, p_buf["Wq_tree"], b_Q_tree)
                        gpu.launch_sgemm(S, d, d, b_c_mat, p_buf[wk_tp_name], b_K_tree)
                        gpu.launch_sgemm(N, d, d, b_s_out, p_buf["Wq_ptr"], b_Q_ptr)
                        gpu.launch_sgemm(SL, d, d, b_h_all, p_buf["Wk_ptr"], b_K_leaf)
                        self._launch_1d("mt_ptr_fwd_q", N, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_int32(max_p), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_q_tgt), vp), (ctypes.c_void_p(b_seg_lens), vp),
                            (ctypes.c_void_p(b_seg_toks), vp), (ctypes.c_void_p(b_s_out), vp),
                            (ctypes.c_void_p(b_Q_tree), vp), (ctypes.c_void_p(b_K_tree), vp),
                            (ctypes.c_void_p(b_Q_ptr), vp), (ctypes.c_void_p(b_K_leaf), vp),
                            (ctypes.c_void_p(p_buf["rec_tree"]), vp), (ctypes.c_void_p(p_buf["w_ptr_gate"]), vp),
                            (ctypes.c_void_p(p_buf["b_ptr_gate"]), vp),
                            (ctypes.c_void_p(b_a_tree), vp), (ctypes.c_void_p(b_hit_sum), vp),
                            (ctypes.c_void_p(b_p_copy_y), vp), (ctypes.c_void_p(b_ptr_gate), vp),
                        ])
                    n_valid_b = int(np.count_nonzero(pack["q_tgt"] > 0))
                    inv_n_valid = float(1.0 / max(float(n_valid_b), 1.0))
                    if has_soft:
                        q_off = 0
                        for bd in bdocs:
                            nq = int(bd["N"])
                            tp = bd.get("teacher_probs")
                            tw = float(bd.get("teacher_weight", 0.0)) if tp is not None else 0.0
                            soft_w_host[q_off : q_off + nq] = tw
                            if tw > 0.0 and tp is not None:
                                teacher_host[q_off : q_off + nq] = tp
                            else:
                                teacher_host[q_off : q_off + nq] = 0.0
                            q_off += nq
                        gpu.write_buffer(b_soft_w, soft_w_host[:N])
                        gpu.write_buffer(b_teacher_probs, teacher_host[:N])
                        self._launch_groups("mt_vocab_softmax_soft_ce", N, 256, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(V), 4),
                            (ctypes.c_float(inv_n_valid), 4),
                            (ctypes.c_int32(use_ptr), 4),
                            (ctypes.c_void_p(p_buf["b_out"]), vp), (ctypes.c_void_p(b_q_tgt), vp),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_p_copy_y), vp), (ctypes.c_void_p(b_ptr_gate), vp),
                            (ctypes.c_void_p(b_soft_w), vp), (ctypes.c_void_p(b_teacher_probs), vp),
                            (ctypes.c_void_p(b_logits), vp), (ctypes.c_void_p(b_row_losses), vp),
                            (ctypes.c_void_p(b_d_gate_raw), vp), (ctypes.c_void_p(b_coeff_ptr), vp),
                        ])
                    elif use_ptr:
                        self._launch_groups("mt_vocab_softmax_ptr_ce", N, 256, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(V), 4),
                            (ctypes.c_float(inv_n_valid), 4),
                            (ctypes.c_void_p(p_buf["b_out"]), vp), (ctypes.c_void_p(b_q_tgt), vp),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_p_copy_y), vp), (ctypes.c_void_p(b_ptr_gate), vp),
                            (ctypes.c_void_p(b_logits), vp), (ctypes.c_void_p(b_row_losses), vp),
                            (ctypes.c_void_p(b_d_gate_raw), vp), (ctypes.c_void_p(b_coeff_ptr), vp),
                        ])
                    else:
                        self._launch_groups("mt_vocab_softmax_ce", N, 256, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(V), 4),
                            (ctypes.c_float(inv_n_valid), 4),
                            (ctypes.c_void_p(p_buf["b_out"]), vp), (ctypes.c_void_p(b_q_tgt), vp),
                            (ctypes.c_void_p(b_logits), vp), (ctypes.c_void_p(b_row_losses), vp),
                        ])

                    # ================= BACKWARD =================
                    gpu.launch_sgemm(d, V, N, b_s_out, b_logits, g_buf["W_out"], transA=True, beta=1.0)
                    gpu.launch_col_sum(N, V, b_logits, g_buf["b_out"])
                    gpu.launch_sgemm(N, d, V, b_logits, p_buf["W_out"], b_ds_tmp, transB=True)

                    if use_ptr:
                        wk_tp_name = "Wq_tree" if cfg.symmetric_qk else "Wk_tree_ptr"
                        self._launch_1d("mt_w_sal_reduce", d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_d_gate_raw), vp), (ctypes.c_void_p(b_s_out), vp),
                            (ctypes.c_void_p(g_buf["w_ptr_gate"]), vp),
                        ])
                        gpu.launch_col_sum(N, 1, b_d_gate_raw, g_buf["b_ptr_gate"])
                        self._launch_1d("mt_ptr_bwd_q", N, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_int32(max_p), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_q_tgt), vp), (ctypes.c_void_p(b_seg_lens), vp),
                            (ctypes.c_void_p(b_seg_toks), vp), (ctypes.c_void_p(b_K_tree), vp),
                            (ctypes.c_void_p(b_Q_ptr), vp), (ctypes.c_void_p(b_K_leaf), vp),
                            (ctypes.c_void_p(b_a_tree), vp), (ctypes.c_void_p(b_hit_sum), vp),
                            (ctypes.c_void_p(b_coeff_ptr), vp), (ctypes.c_void_p(b_d_gate_raw), vp),
                            (ctypes.c_void_p(p_buf["w_ptr_gate"]), vp),
                            (ctypes.c_void_p(b_d_tree_scores), vp), (ctypes.c_void_p(b_d_leaf_scores), vp),
                            (ctypes.c_void_p(b_dQ_tree), vp), (ctypes.c_void_p(b_dQ_ptr), vp),
                            (ctypes.c_void_p(b_d_rec_tree_rows), vp), (ctypes.c_void_p(b_ds_tmp), vp),
                        ])
                        gpu.launch_col_sum(N, 1, b_d_rec_tree_rows, g_buf["rec_tree"])
                        self._launch_1d("mt_ptr_bwd_k_tree", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(max_p), 4),
                            (ctypes.c_void_p(b_seg_doc_p0), vp), (ctypes.c_void_p(b_seg_doc_p1), vp),
                            (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                            (ctypes.c_void_p(b_Q_tree), vp), (ctypes.c_void_p(b_d_tree_scores), vp),
                            (ctypes.c_void_p(b_dK_tree), vp),
                        ])
                        self._launch_1d("mt_ptr_bwd_k_leaf", SL * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_int32(max_p), 4),
                            (ctypes.c_void_p(b_seg_lens), vp),
                            (ctypes.c_void_p(b_seg_doc_p0), vp), (ctypes.c_void_p(b_seg_doc_p1), vp),
                            (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                            (ctypes.c_void_p(b_Q_ptr), vp), (ctypes.c_void_p(b_hit_sum), vp),
                            (ctypes.c_void_p(b_d_leaf_scores), vp), (ctypes.c_void_p(b_dK_leaf), vp),
                        ])
                        gpu.launch_sgemm(d, d, N, b_s_out, b_dQ_tree, g_buf["Wq_tree"], transA=True, beta=1.0)
                        gpu.launch_sgemm(d, d, S, b_c_mat, b_dK_tree, g_buf[wk_tp_name], transA=True, beta=1.0)
                        gpu.launch_sgemm(N, d, d, b_dQ_tree, p_buf["Wq_tree"], b_ds_tmp, transB=True, beta=1.0)
                        gpu.launch_sgemm(S, d, d, b_dK_tree, p_buf[wk_tp_name], b_dc_mat, transB=True, beta=1.0)
                        gpu.launch_sgemm(d, d, N, b_s_out, b_dQ_ptr, g_buf["Wq_ptr"], transA=True, beta=1.0)
                        gpu.launch_sgemm(N, d, d, b_dQ_ptr, p_buf["Wq_ptr"], b_ds_tmp, transB=True, beta=1.0)
                        gpu.launch_sgemm(d, d, SL, b_h_all, b_dK_leaf, g_buf["Wk_ptr"], transA=True, beta=1.0)
                        gpu.launch_sgemm(SL, d, d, b_dK_leaf, p_buf["Wk_ptr"], b_dh_all, transB=True, beta=1.0)

                    self._launch_groups("mt_layernorm_bwd_dx", N, 64, [
                        (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_s_out_xhat), vp),
                        (ctypes.c_void_p(b_s_out_istd), vp), (ctypes.c_void_p(p_buf["ln_out_g"]), vp),
                        (ctypes.c_void_p(b_ds), vp),
                    ])
                    self._launch_1d("mt_layernorm_bwd_gb", d, [
                        (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_s_out_xhat), vp),
                        (ctypes.c_void_p(g_buf["ln_out_g"]), vp), (ctypes.c_void_p(g_buf["ln_out_b"]), vp),
                    ])

                    for r in range(R - 1, -1, -1):
                        if use_deep and (r + 1 < R):
                            self._launch_1d("mt_deep_bwd_extract_zero", N * d, [
                                (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                                (ctypes.c_void_p(b_dh_cur), vp), (ctypes.c_void_p(b_ds), vp),
                            ])
                        wk_name = f"Wq_{r}" if cfg.symmetric_qk else ("Wk_tree" if cfg.shared_tree_kv else f"Wk_{r}")
                        wv_name = "Wv_tree" if cfg.shared_tree_kv else f"Wv_{r}"

                        # FFN backward (reuse dead b_u_hop as dropout-masked gradient buffer when dropout > 0)
                        if use_dropout:
                            seed_f = (drop_step_seed ^ ((r * 2 + 2) * 0x9E3779B9)) & 0xFFFFFFFF
                            self._launch_1d("mt_dropout_apply", N * d, [
                                (ctypes.c_int32(N * d), 4),
                                (ctypes.c_uint32(seed_f), 4),
                                (ctypes.c_float(drop_p), 4), (ctypes.c_float(drop_inv_keep), 4),
                                (ctypes.c_void_p(b_ds), vp), (ctypes.c_void_p(b_u_hop), vp),
                            ])
                            b_ds_ff_in = b_u_hop
                        else:
                            b_ds_ff_in = b_ds
                        gpu.launch_sgemm(ff, d, N, b_ff_h_hop[r], b_ds_ff_in, g_buf[f"W2_{r}"], transA=True, beta=1.0)
                        gpu.launch_col_sum(N, d, b_ds_ff_in, g_buf[f"b2_{r}"])
                        gpu.launch_sgemm(N, ff, d, b_ds_ff_in, p_buf[f"W2_{r}"], b_dff_h, transB=True)
                        if use_silu:
                            self._launch_1d("mt_silu_bwd", N * ff, [
                                (ctypes.c_int32(N * ff), 4),
                                (ctypes.c_void_p(b_dff_h), vp), (ctypes.c_void_p(b_ff_pre_hop[r]), vp),
                                (ctypes.c_void_p(b_dff_pre), vp),
                            ])
                        else:
                            self._launch_1d("mt_tanh_bwd", N * ff, [
                                (ctypes.c_int32(N * ff), 4),
                                (ctypes.c_void_p(b_dff_h), vp), (ctypes.c_void_p(b_ff_h_hop[r]), vp),
                                (ctypes.c_void_p(b_dff_pre), vp),
                            ])
                        gpu.launch_sgemm(d, ff, N, b_ln2_out[r], b_dff_pre, g_buf[f"W1_{r}"], transA=True, beta=1.0)
                        gpu.launch_col_sum(N, ff, b_dff_pre, g_buf[f"b1_{r}"])
                        gpu.launch_sgemm(N, d, ff, b_dff_pre, p_buf[f"W1_{r}"], b_ds_tmp, transB=True)
                        self._launch_groups("mt_layernorm_bwd_dx", N, 64, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_ln2_xhat[r]), vp),
                            (ctypes.c_void_p(b_ln2_istd[r]), vp), (ctypes.c_void_p(p_buf[f"ln2_g_{r}"]), vp),
                            (ctypes.c_void_p(b_ds_mid), vp),
                        ])
                        self._launch_1d("mt_layernorm_bwd_gb", d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_ln2_xhat[r]), vp),
                            (ctypes.c_void_p(g_buf[f"ln2_g_{r}"]), vp), (ctypes.c_void_p(g_buf[f"ln2_b_{r}"]), vp),
                        ])
                        gpu.launch_vec_add(N * d, b_ds, b_ds_mid, b_ds_mid)

                        # Wo backward
                        if use_dropout:
                            seed_a = (drop_step_seed ^ ((r * 2 + 1) * 0x9E3779B9)) & 0xFFFFFFFF
                            self._launch_1d("mt_dropout_apply", N * d, [
                                (ctypes.c_int32(N * d), 4),
                                (ctypes.c_uint32(seed_a), 4),
                                (ctypes.c_float(drop_p), 4), (ctypes.c_float(drop_inv_keep), 4),
                                (ctypes.c_void_p(b_ds_mid), vp), (ctypes.c_void_p(b_u_hop), vp),
                            ])
                            b_ds_u_in = b_u_hop
                        else:
                            b_ds_u_in = b_ds_mid
                        gpu.launch_sgemm(d, d, N, b_M_hop[r], b_ds_u_in, g_buf[f"Wo_{r}"], transA=True, beta=1.0)
                        gpu.launch_col_sum(N, d, b_ds_u_in, g_buf[f"bo_{r}"])
                        gpu.launch_sgemm(N, d, d, b_ds_u_in, p_buf[f"Wo_{r}"], b_dM, transB=True)

                        # Unified attention backward
                        self._launch_1d("mt_unified_attn_bwd_q", N * h, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(h), 4), (ctypes.c_int32(dk), 4),
                            (ctypes.c_int32(L), 4), (ctypes.c_int32(max_p), 4),
                            (ctypes.c_int32(use_local), 4), (ctypes.c_int32(use_prev), 4),
                            (ctypes.c_int32(sec_sz), 4), (ctypes.c_float(sec_prior), 4), (ctypes.c_int32(K_stride), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                            (ctypes.c_void_p(b_q_doc_p0), vp), (ctypes.c_void_p(b_seg_lens), vp),
                            (ctypes.c_void_p(b_seg_to_sec), vp), (ctypes.c_void_p(b_sec_p_end), vp),
                            (ctypes.c_void_p(b_K_pass_hop[r]), vp), (ctypes.c_void_p(b_V_pass_hop[r]), vp),
                            (ctypes.c_void_p(b_K_sec_hop[r]), vp),
                            (ctypes.c_void_p(b_K_loc_hop[r] if use_local else b_K_pass_hop[r]), vp),
                            (ctypes.c_void_p(b_V_loc_hop[r] if use_local else b_V_pass_hop[r]), vp),
                            (ctypes.c_void_p(b_attn_hop[r]), vp), (ctypes.c_void_p(b_dM), vp),
                            (ctypes.c_void_p(b_dQ), vp), (ctypes.c_void_p(b_d_scores), vp),
                            (ctypes.c_void_p(b_d_rec_rows), vp), (ctypes.c_void_p(b_d_loc_rec_rows), vp),
                            (ctypes.c_void_p(b_d_null_rows), vp),
                        ])
                        gpu.launch_col_sum(N, h, b_d_rec_rows, g_buf[f"rec_{r}"])
                        gpu.launch_col_sum(N, h, b_d_null_rows, g_buf[f"null_{r}"])
                        if use_local:
                            gpu.launch_col_sum(N, h, b_d_loc_rec_rows, g_buf[f"loc_rec_{r}"])

                        # Deterministic KV backward: Passages
                        self._launch_1d("mt_attn_bwd_kv_pass", S * h, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(h), 4), (ctypes.c_int32(dk), 4),
                            (ctypes.c_int32(max_p), 4), (ctypes.c_int32(K_stride), 4),
                            (ctypes.c_void_p(b_seg_doc_p0), vp), (ctypes.c_void_p(b_seg_doc_p1), vp),
                            (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                            (ctypes.c_void_p(b_Q_hop[r]), vp), (ctypes.c_void_p(b_dM), vp),
                            (ctypes.c_void_p(b_attn_hop[r]), vp), (ctypes.c_void_p(b_d_scores), vp),
                            (ctypes.c_void_p(b_dK_pass), vp), (ctypes.c_void_p(b_dV_pass), vp),
                        ])
                        gpu.launch_sgemm(d, d, N, b_ln1_out[r], b_dQ, g_buf[f"Wq_{r}"], transA=True, beta=1.0)
                        if use_topdown:
                            gpu.launch_sgemm(d, d, N, b_plan_q, b_dQ, g_buf[f"W_td_q_{r}"], transA=True, beta=1.0)
                            gpu.launch_sgemm(N, d, d, b_dQ, p_buf[f"W_td_q_{r}"], b_dplan_q, transB=True, beta=1.0)
                        gpu.launch_sgemm(d, d, S, b_c_mat, b_dK_pass, g_buf[wk_name], transA=True, beta=1.0)
                        gpu.launch_sgemm(d, d, S, b_c_mat, b_dV_pass, g_buf[wv_name], transA=True, beta=1.0)
                        gpu.launch_sgemm(S, d, d, b_dK_pass, p_buf[wk_name], b_dc_mat, transB=True, beta=1.0)
                        gpu.launch_sgemm(S, d, d, b_dV_pass, p_buf[wv_name], b_dc_mat, transB=True, beta=1.0)

                        # Deterministic K backward: Sections
                        if sec_sz > 0 and G > 0:
                            self._launch_1d("mt_attn_bwd_k_sec", G * h, [
                                (ctypes.c_int32(G), 4), (ctypes.c_int32(h), 4), (ctypes.c_int32(dk), 4),
                                (ctypes.c_int32(max_p), 4), (ctypes.c_float(sec_prior), 4), (ctypes.c_int32(K_stride), 4),
                                (ctypes.c_void_p(b_sec_p_start), vp), (ctypes.c_void_p(b_sec_p_end), vp),
                                (ctypes.c_void_p(b_seg_doc_p0), vp), (ctypes.c_void_p(b_seg_doc_p1), vp),
                                (ctypes.c_void_p(b_seg_to_sec), vp),
                                (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                                (ctypes.c_void_p(b_Q_hop[r]), vp), (ctypes.c_void_p(b_d_scores), vp),
                                (ctypes.c_void_p(b_dK_sec), vp),
                            ])
                            gpu.launch_sgemm(d, d, G, b_sec_mat, b_dK_sec, g_buf[wk_name], transA=True, beta=1.0)
                            gpu.launch_sgemm(G, d, d, b_dK_sec, p_buf[wk_name], b_dsec_mat, transB=True, beta=1.0)

                        # Deterministic KV backward: Local & Prev Leaves
                        if use_local:
                            self._launch_1d("mt_attn_bwd_kv_loc", SL * h, [
                                (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(h), 4),
                                (ctypes.c_int32(dk), 4), (ctypes.c_int32(max_p), 4),
                                (ctypes.c_int32(use_prev), 4), (ctypes.c_int32(K_stride), 4),
                                (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_seg_doc_p1), vp),
                                (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                                (ctypes.c_void_p(b_q_loc), vp),
                                (ctypes.c_void_p(b_Q_hop[r]), vp), (ctypes.c_void_p(b_dM), vp),
                                (ctypes.c_void_p(b_attn_hop[r]), vp), (ctypes.c_void_p(b_d_scores), vp),
                                (ctypes.c_void_p(b_dK_loc), vp), (ctypes.c_void_p(b_dV_loc), vp),
                            ])
                            h_src_r = b_h_layers[r] if use_deep else b_h_all
                            dh_target = b_dh_cur if use_deep else b_dh_all
                            gpu.launch_sgemm(d, d, SL, h_src_r, b_dK_loc, g_buf[wk_name], transA=True, beta=1.0)
                            gpu.launch_sgemm(d, d, SL, h_src_r, b_dV_loc, g_buf[wv_name], transA=True, beta=1.0)
                            gpu.launch_sgemm(SL, d, d, b_dK_loc, p_buf[wk_name], dh_target, transB=True, beta=1.0)
                            gpu.launch_sgemm(SL, d, d, b_dV_loc, p_buf[wv_name], dh_target, transB=True, beta=1.0)

                        # dQ -> ln1 -> ds
                        gpu.launch_sgemm(N, d, d, b_dQ, p_buf[f"Wq_{r}"], b_ds_tmp, transB=True)
                        self._launch_groups("mt_layernorm_bwd_dx", N, 64, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_ln1_xhat[r]), vp),
                            (ctypes.c_void_p(b_ln1_istd[r]), vp), (ctypes.c_void_p(p_buf[f"ln1_g_{r}"]), vp),
                            (ctypes.c_void_p(b_ds), vp),
                        ])
                        self._launch_1d("mt_layernorm_bwd_gb", d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_ds_tmp), vp), (ctypes.c_void_p(b_ln1_xhat[r]), vp),
                            (ctypes.c_void_p(g_buf[f"ln1_g_{r}"]), vp), (ctypes.c_void_p(g_buf[f"ln1_b_{r}"]), vp),
                        ])
                        gpu.launch_vec_add(N * d, b_ds_mid, b_ds, b_ds)

                    if use_deep:
                        gpu.launch_vec_add(SL * d, b_dh_all, b_dh_cur, b_dh_all)

                    # Section backward -> dc_mat
                    if sec_sz > 0 and G > 0:
                        self._launch_groups("mt_layernorm_bwd_dx", G, 64, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_dsec_mat), vp), (ctypes.c_void_p(b_sec_xhat), vp),
                            (ctypes.c_void_p(b_sec_istd), vp), (ctypes.c_void_p(p_buf["ln_sec_g"]), vp),
                            (ctypes.c_void_p(b_dsec_raw), vp),
                        ])
                        self._launch_1d("mt_layernorm_bwd_gb", d, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_dsec_mat), vp), (ctypes.c_void_p(b_sec_xhat), vp),
                            (ctypes.c_void_p(g_buf["ln_sec_g"]), vp), (ctypes.c_void_p(g_buf["ln_sec_b"]), vp),
                        ])
                        self._launch_1d("mt_tanh_bwd", G * d, [
                            (ctypes.c_int32(G * d), 4),
                            (ctypes.c_void_p(b_dsec_raw), vp), (ctypes.c_void_p(b_sec_nl), vp),
                            (ctypes.c_void_p(b_dsec_pre), vp),
                        ])
                        gpu.launch_sgemm(d, d, G, b_sec_pool, b_dsec_pre, g_buf["W_sec"], transA=True, beta=1.0)
                        gpu.launch_col_sum(G, d, b_dsec_pre, g_buf["b_sec"])
                        gpu.launch_sgemm(G, d, d, b_dsec_pre, p_buf["W_sec"], b_dsec_pool, transB=True)
                        self._launch_groups("mt_sec_pool_bwd", G, 64, [
                            (ctypes.c_int32(G), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_sec_p_start), vp), (ctypes.c_void_p(b_sec_p_end), vp),
                            (ctypes.c_void_p(b_c_mat), vp), (ctypes.c_void_p(p_buf["w_sec_sal"]), vp),
                            (ctypes.c_void_p(b_sec_alpha), vp), (ctypes.c_void_p(b_dsec_pool), vp),
                            (ctypes.c_void_p(b_dsec_raw), vp),
                            (ctypes.c_void_p(b_dc_mat), vp), (ctypes.c_void_p(b_dsec_sal_logits), vp),
                        ])
                        self._launch_1d("mt_w_sal_reduce", d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_dsec_sal_logits), vp), (ctypes.c_void_p(b_c_mat), vp),
                            (ctypes.c_void_p(g_buf["w_sec_sal"]), vp),
                        ])

                    # Active Level-2 Macro Planner backward (top-down anchor + query demand + JEPA cosine loss)
                    if use_topdown:
                        self._launch_1d("mt_td_anchor_bwd", N * d, [
                            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_doc_p0), vp),
                            (ctypes.c_void_p(b_ds), vp), (ctypes.c_void_p(b_u_td), vp), (ctypes.c_void_p(b_g_td), vp),
                            (ctypes.c_void_p(b_da_td), vp), (ctypes.c_void_p(b_dz_td), vp),
                        ])
                        gpu.launch_sgemm(d, d, N, b_plan_q, b_da_td, g_buf["W_td_s"], transA=True, beta=1.0)
                        self._col_sum_add(N, d, b_da_td, g_buf["b_td_s"])
                        gpu.launch_sgemm(d, d, N, b_s_init_td, b_dz_td, g_buf["W_td_gs"], transA=True, beta=1.0)
                        gpu.launch_sgemm(d, d, N, b_plan_q, b_dz_td, g_buf["W_td_gp"], transA=True, beta=1.0)
                        self._col_sum_add(N, d, b_dz_td, g_buf["b_td_g"])
                        gpu.launch_sgemm(N, d, d, b_dz_td, p_buf["W_td_gs"], b_ds, transB=True, beta=1.0)
                        gpu.launch_sgemm(N, d, d, b_da_td, p_buf["W_td_s"], b_dplan_q, transB=True, beta=1.0)
                        gpu.launch_sgemm(N, d, d, b_dz_td, p_buf["W_td_gp"], b_dplan_q, transB=True, beta=1.0)

                        # Deterministic gather-reduce dplan_q -> dplan_vec (zero atomics; zeros doc first seg!)
                        self._launch_1d("mt_dplan_seg_reduce", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp),
                            (ctypes.c_void_p(b_seg_q_start), vp), (ctypes.c_void_p(b_seg_q_end), vp),
                            (ctypes.c_void_p(b_dplan_q), vp), (ctypes.c_void_p(b_dplan_vec), vp),
                        ])
                        if macro_pred_w > 0.0:
                            self._launch_1d("mt_macro_cos_bwd", S, [
                                (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                                (ctypes.c_float(macro_pred_w), 4),
                                (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_seg_macro_w), vp),
                                (ctypes.c_void_p(b_plan_vec), vp), (ctypes.c_void_p(b_c_mat), vp),
                                (ctypes.c_void_p(b_dplan_vec), vp), (ctypes.c_void_p(b_macro_losses), vp),
                            ])
                        self._launch_groups("mt_layernorm_bwd_dx", S, 64, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_dplan_vec), vp), (ctypes.c_void_p(b_plan_xhat), vp),
                            (ctypes.c_void_p(b_plan_istd), vp), (ctypes.c_void_p(p_buf["ln_plan_g"]), vp),
                            (ctypes.c_void_p(b_dplan_raw), vp),
                        ])
                        self._launch_1d("mt_layernorm_bwd_gb", d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_dplan_vec), vp), (ctypes.c_void_p(b_plan_xhat), vp),
                            (ctypes.c_void_p(g_buf["ln_plan_g"]), vp), (ctypes.c_void_p(g_buf["ln_plan_b"]), vp),
                        ])
                        gpu.launch_sgemm(d, d, S, b_p_macro, b_dplan_raw, g_buf["W_plan"], transA=True, beta=1.0)
                        self._col_sum_add(S, d, b_dplan_raw, g_buf["b_plan"])
                        gpu.launch_sgemm(S, d, d, b_dplan_raw, p_buf["W_plan"], b_dp_macro, transB=True)

                        if max_S_doc > 1:
                            gpu.launch_zero_buf(B_docs * d, b_dh_mp_next)
                            for p_step in range(max_S_doc - 1, 0, -1):
                                self._launch_1d("mt_macro_step_bwd", B_docs * d, [
                                    (ctypes.c_int32(B_docs), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(p_step), 4),
                                    (ctypes.c_void_p(b_doc_p0), vp), (ctypes.c_void_p(b_doc_p1), vp),
                                    (ctypes.c_void_p(b_c_mat), vp), (ctypes.c_void_p(b_p_macro), vp),
                                    (ctypes.c_void_p(b_u_mp), vp), (ctypes.c_void_p(b_g_mp), vp),
                                    (ctypes.c_void_p(b_dp_macro), vp), (ctypes.c_void_p(b_dh_mp_next), vp),
                                    (ctypes.c_void_p(b_x_prev_b), vp), (ctypes.c_void_p(b_h_prev_b), vp),
                                    (ctypes.c_void_p(b_dpre_mp_u), vp), (ctypes.c_void_p(b_dpre_mp_g), vp),
                                    (ctypes.c_void_p(b_dc_mat), vp), (ctypes.c_void_p(b_mp_h_cur), vp),
                                ])
                                gpu.launch_sgemm(d, d, B_docs, b_x_prev_b, b_dpre_mp_u, g_buf["W_mp_x"], transA=True, beta=1.0)
                                gpu.launch_sgemm(d, d, B_docs, b_h_prev_b, b_dpre_mp_u, g_buf["W_mp_h"], transA=True, beta=1.0)
                                self._col_sum_add(B_docs, d, b_dpre_mp_u, g_buf["b_mp_u"])
                                gpu.launch_sgemm(d, d, B_docs, b_x_prev_b, b_dpre_mp_g, g_buf["W_mg_x"], transA=True, beta=1.0)
                                gpu.launch_sgemm(d, d, B_docs, b_h_prev_b, b_dpre_mp_g, g_buf["W_mg_h"], transA=True, beta=1.0)
                                self._col_sum_add(B_docs, d, b_dpre_mp_g, g_buf["b_mg"])
                                # Backprop dpre_mp_u / dpre_mp_g into dc_mat[s-1] and dh_mp_next
                                gpu.launch_sgemm(B_docs, d, d, b_dpre_mp_u, p_buf["W_mp_x"], b_mp_hu, transB=True)
                                gpu.launch_sgemm(B_docs, d, d, b_dpre_mp_g, p_buf["W_mg_x"], b_mp_hu, transB=True, beta=1.0)
                                self._launch_1d("mt_macro_add_dc_prev", B_docs * d, [
                                    (ctypes.c_int32(B_docs), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(p_step), 4),
                                    (ctypes.c_void_p(b_doc_p0), vp), (ctypes.c_void_p(b_doc_p1), vp),
                                    (ctypes.c_void_p(b_mp_hu), vp), (ctypes.c_void_p(b_dc_mat), vp),
                                ])
                                self._copy_buf(B_docs * d, b_mp_h_cur, b_dh_mp_next)
                                gpu.launch_sgemm(B_docs, d, d, b_dpre_mp_u, p_buf["W_mp_h"], b_dh_mp_next, transB=True, beta=1.0)
                                gpu.launch_sgemm(B_docs, d, d, b_dpre_mp_g, p_buf["W_mg_h"], b_dh_mp_next, transB=True, beta=1.0)

                    # Passage LN & prev_link backward
                    self._launch_groups("mt_layernorm_bwd_dx", S, 64, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_dc_mat), vp), (ctypes.c_void_p(b_c_xhat), vp),
                        (ctypes.c_void_p(b_c_istd), vp), (ctypes.c_void_p(p_buf["ln_c_g"]), vp),
                        (ctypes.c_void_p(b_dc_linked), vp),
                    ])
                    self._launch_1d("mt_layernorm_bwd_gb", d, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_dc_mat), vp), (ctypes.c_void_p(b_c_xhat), vp),
                        (ctypes.c_void_p(g_buf["ln_c_g"]), vp), (ctypes.c_void_p(g_buf["ln_c_b"]), vp),
                    ])
                    if cfg.enable_prev_link:
                        self._launch_1d("mt_prev_link_bwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_dc_linked), vp),
                            (ctypes.c_void_p(b_u_prev), vp), (ctypes.c_void_p(b_g_prev), vp),
                            (ctypes.c_void_p(b_da_prev), vp), (ctypes.c_void_p(b_dz_prev), vp),
                        ])
                        gpu.launch_sgemm(d, d, S, b_c_prev, b_da_prev, g_buf["W_prev_u"], transA=True, beta=1.0)
                        gpu.launch_col_sum(S, d, b_da_prev, g_buf["b_prev_u"])
                        gpu.launch_sgemm(d, d, S, b_c_raw, b_dz_prev, g_buf["W_prev_gc"], transA=True, beta=1.0)
                        gpu.launch_sgemm(d, d, S, b_c_prev, b_dz_prev, g_buf["W_prev_gp"], transA=True, beta=1.0)
                        gpu.launch_col_sum(S, d, b_dz_prev, g_buf["b_prev_g"])

                        self._copy_buf(S * d, b_dc_linked, b_dc_raw)
                        gpu.launch_sgemm(S, d, d, b_dz_prev, p_buf["W_prev_gc"], b_dc_raw, transB=True, beta=1.0)
                        gpu.launch_sgemm(S, d, d, b_da_prev, p_buf["W_prev_u"], b_dc_prev, transB=True)
                        gpu.launch_sgemm(S, d, d, b_dz_prev, p_buf["W_prev_gp"], b_dc_prev, transB=True, beta=1.0)
                        self._launch_1d("mt_prev_shift_bwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                            (ctypes.c_void_p(b_seg_has_prev), vp), (ctypes.c_void_p(b_dc_prev), vp),
                            (ctypes.c_void_p(b_dc_raw), vp),
                        ])
                    else:
                        self._copy_buf(S * d, b_dc_linked, b_dc_raw)

                    # Passage pool & c_vec backward
                    self._launch_1d("mt_cvec_bwd", S * d, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_dc_raw), vp), (ctypes.c_void_p(b_c_nonlin), vp),
                        (ctypes.c_void_p(b_dc_pre), vp),
                    ])
                    gpu.launch_sgemm(d, d, S, b_h_cur_s, b_dc_pre, g_buf["W_cend"], transA=True, beta=1.0)
                    gpu.launch_sgemm(d, d, S, b_sal_pool, b_dc_pre, g_buf["W_csal"], transA=True, beta=1.0)
                    gpu.launch_col_sum(S, d, b_dc_pre, g_buf["b_c"])

                    self._copy_buf(S * d, b_dc_raw, b_dh_next_s)
                    gpu.launch_sgemm(S, d, d, b_dc_pre, p_buf["W_cend"], b_dh_next_s, transB=True, beta=1.0)
                    self._copy_buf(S * d, b_dc_raw, b_dsal_pool)
                    gpu.launch_sgemm(S, d, d, b_dc_pre, p_buf["W_csal"], b_dsal_pool, transB=True, beta=1.0)

                    # Scatter ds into dh_all & salience pool backward
                    self._launch_1d("mt_scatter_q_add", N * d, [
                        (ctypes.c_int32(N), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_q_seg), vp), (ctypes.c_void_p(b_q_loc), vp),
                        (ctypes.c_void_p(b_ds), vp), (ctypes.c_void_p(b_dh_all), vp),
                    ])
                    self._launch_groups("mt_sal_pool_bwd", S, 64, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_h_all), vp),
                        (ctypes.c_void_p(p_buf["w_sal"]), vp), (ctypes.c_void_p(b_sal_alpha), vp),
                        (ctypes.c_void_p(b_dsal_pool), vp), (ctypes.c_void_p(b_dh_all), vp),
                        (ctypes.c_void_p(b_dsal_logits), vp),
                    ])
                    self._launch_1d("mt_w_sal_reduce", d, [
                        (ctypes.c_int32(SL), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_dsal_logits), vp), (ctypes.c_void_p(b_h_all), vp),
                        (ctypes.c_void_p(g_buf["w_sal"]), vp),
                    ])

                    # Segment encoder backward (t = L-1 .. 0)
                    for t in range(L - 1, -1, -1):
                        self._launch_1d("mt_seg_enc_step_bwd", S * d, [
                            (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(t), 4),
                            (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_x_emb), vp),
                            (ctypes.c_void_p(b_h_all), vp), (ctypes.c_void_p(b_u_all), vp), (ctypes.c_void_p(b_g_all), vp),
                            (ctypes.c_void_p(b_dh_all), vp), (ctypes.c_void_p(b_dh_next_s), vp),
                            (ctypes.c_void_p(b_dx_emb), vp), (ctypes.c_void_p(b_dpre_u_t), vp),
                            (ctypes.c_void_p(b_dpre_g_t), vp), (ctypes.c_void_p(b_dh_prev_d), vp),
                        ])
                        # Accumulate xe_u / xe_g / b_u / b_g / W_uh / W_gh
                        # Store dpre_u_t / dpre_g_t into b_xe_u / b_xe_g at timestep t? Simpler: direct SGEMM at each step or reuse!
                        # Even simpler & exact: gather h_prev_t via a_offset? Wait: layout is (S, L, d), not (L, S, d)!
                        # Copy slice t from (S, L, d) is non-contiguous, so use b_hu_t / b_hg_t as (S, d) scratch!
                        self._extract_timestep(S, L, d, t, b_x_emb, b_hu_t)
                        gpu.launch_sgemm(d, d, S, b_hu_t, b_dpre_u_t, g_buf["W_ue"], transA=True, beta=1.0)
                        gpu.launch_sgemm(d, d, S, b_hu_t, b_dpre_g_t, g_buf["W_ge"], transA=True, beta=1.0)
                        self._col_sum_add(S, d, b_dpre_u_t, g_buf["b_u"])
                        self._col_sum_add(S, d, b_dpre_g_t, g_buf["b_g"])
                        gpu.launch_sgemm(S, d, d, b_dpre_u_t, p_buf["W_ue"], b_hg_t, transB=True)
                        gpu.launch_sgemm(S, d, d, b_dpre_g_t, p_buf["W_ge"], b_hg_t, transB=True, beta=1.0)
                        self._add_to_timestep(S, L, d, t, b_hg_t, b_dx_emb)
                        if t > 0:
                            self._extract_timestep(S, L, d, t - 1, b_h_all, b_hu_t)
                            gpu.launch_sgemm(d, d, S, b_hu_t, b_dpre_u_t, g_buf["W_uh"], transA=True, beta=1.0)
                            gpu.launch_sgemm(d, d, S, b_hu_t, b_dpre_g_t, g_buf["W_gh"], transA=True, beta=1.0)
                            self._copy_buf(S * d, b_dh_prev_d, b_dh_next_s)
                            gpu.launch_sgemm(S, d, d, b_dpre_u_t, p_buf["W_uh"], b_dh_next_s, transB=True, beta=1.0)
                            gpu.launch_sgemm(S, d, d, b_dpre_g_t, p_buf["W_gh"], b_dh_next_s, transB=True, beta=1.0)

                    # Deterministic embedding & position grad reduction
                    self._launch_1d("mt_pos_grad_reduce", L * d, [
                        (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_seg_lens), vp), (ctypes.c_void_p(b_dx_emb), vp),
                        (ctypes.c_void_p(g_buf["P_pos"]), vp),
                    ])
                    self._launch_1d("mt_emb_grad_reduce", n_uniq * d, [
                        (ctypes.c_int32(len(pack["occ_sl"])), 4), (ctypes.c_int32(d), 4),
                        (ctypes.c_void_p(b_uniq_toks), vp), (ctypes.c_void_p(b_tok_offsets), vp),
                        (ctypes.c_void_p(b_occ_sl), vp), (ctypes.c_int32(n_uniq), 4),
                        (ctypes.c_void_p(b_dx_emb), vp), (ctypes.c_void_p(g_buf["E"]), vp),
                    ])

                    # ================= GPU GLOBAL L2 CLIP + ADAMW UPDATE =================
                    model._step += 1
                    lr_cur = cfg.lr * lr_scale
                    bc1 = 1.0 - 0.9 ** model._step
                    bc2 = 1.0 - 0.999 ** model._step
                    lr_step = float(lr_cur * np.sqrt(bc2) / bc1)
                    wd_scale = float(max(0.0, 1.0 - lr_cur * cfg.weight_decay))
                    for name in p_buf:
                        slot_off, ng = p_norm_groups[name]
                        self._launch_groups("mt_grad_sum_sq", ng, 256, [
                            (ctypes.c_int32(p_sizes[name]), 4),
                            (ctypes.c_int32(slot_off), 4),
                            (ctypes.c_void_p(g_buf[name]), vp),
                            (ctypes.c_void_p(b_grad_sq), vp),
                        ])
                    self._launch_groups("mt_compute_clip_scale", 1, 256, [
                        (ctypes.c_int32(total_norm_slots), 4),
                        (ctypes.c_float(float(cfg.grad_clip)), 4),
                        (ctypes.c_void_p(b_grad_sq), vp),
                        (ctypes.c_void_p(b_clip_scale), vp),
                    ])
                    for name in p_buf:
                        self._launch_1d("mt_adamw_clipped", p_sizes[name], [
                            (ctypes.c_int32(p_sizes[name]), 4),
                            (ctypes.c_float(lr_step), 4),
                            (ctypes.c_float(wd_scale if p_is_2d[name] else 1.0), 4),
                            (ctypes.c_void_p(b_clip_scale), vp),
                            (ctypes.c_void_p(p_buf[name]), vp),
                            (ctypes.c_void_p(g_buf[name]), vp),
                            (ctypes.c_void_p(m_buf[name]), vp),
                            (ctypes.c_void_p(v_buf[name]), vp),
                        ])

                    # Only 1 tiny readback per step: scalar mean loss over valid (tgt > 0) targets!
                    gpu.read_buffer(b_row_losses, row_losses_host[:N])
                    loss_val = float(np.sum(row_losses_host[:N])) * inv_n_valid
                    if use_topdown and macro_pred_w > 0.0:
                        gpu.read_buffer(b_macro_losses, macro_losses_host[:S])
                        loss_val += float(np.sum(macro_losses_host[:S]))
                    ep_losses.append(loss_val)
                    step_global += 1
                    if log_every > 0 and step_global % log_every == 0:
                        print(
                            f"  [MemoryTreeQKV/GPU] ep={ep+1}/{epochs} step={step_global}/{total_steps_est} "
                            f"loss={float(np.mean(ep_losses[-log_every:])):.4f}",
                            flush=True,
                        )
                if ep_losses:
                    history.append(float(np.mean(ep_losses)))

            # Sync trained weights & Adam states back to host
            gpu.finish()
            for name in p_buf:
                host_p = np.empty_like(model.params[name], dtype=np.float32)
                host_m = np.empty_like(model._m[name], dtype=np.float32)
                host_v = np.empty_like(model._v[name], dtype=np.float32)
                gpu.read_buffer(p_buf[name], host_p)
                gpu.read_buffer(m_buf[name], host_m)
                gpu.read_buffer(v_buf[name], host_v)
                model.params[name] = host_p.astype(model._dtype, copy=False)
                model._m[name] = host_m.astype(model._dtype, copy=False)
                model._v[name] = host_v.astype(model._dtype, copy=False)
            return history
        finally:
            for b in bufs:
                try:
                    gpu.release_buffer(b)
                except Exception:
                    pass

    def _extract_timestep(self, S: int, L: int, d: int, t: int, b_src: ctypes.c_void_p, b_dst: ctypes.c_void_p) -> None:
        if "mt_extract_t" not in self._kernels:
            self._compile_extra_timestep_kernels()
        vp = ctypes.sizeof(ctypes.c_void_p)
        self._launch_1d("mt_extract_t", S * d, [
            (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(t), 4),
            (ctypes.c_void_p(b_src), vp), (ctypes.c_void_p(b_dst), vp),
        ])

    def _add_to_timestep(self, S: int, L: int, d: int, t: int, b_src: ctypes.c_void_p, b_dst: ctypes.c_void_p) -> None:
        if "mt_add_t" not in self._kernels:
            self._compile_extra_timestep_kernels()
        vp = ctypes.sizeof(ctypes.c_void_p)
        self._launch_1d("mt_add_t", S * d, [
            (ctypes.c_int32(S), 4), (ctypes.c_int32(L), 4), (ctypes.c_int32(d), 4), (ctypes.c_int32(t), 4),
            (ctypes.c_void_p(b_src), vp), (ctypes.c_void_p(b_dst), vp),
        ])

    def _add_row_bias(self, N: int, d: int, b_mat: ctypes.c_void_p, b_bias: ctypes.c_void_p) -> None:
        if "mt_add_row_bias" not in self._kernels:
            self._compile_extra_timestep_kernels()
        vp = ctypes.sizeof(ctypes.c_void_p)
        self._launch_1d("mt_add_row_bias", N * d, [
            (ctypes.c_int32(N * d), 4), (ctypes.c_int32(d), 4),
            (ctypes.c_void_p(b_mat), vp), (ctypes.c_void_p(b_bias), vp),
        ])

    def _col_sum_add(self, N: int, d: int, b_mat: ctypes.c_void_p, b_out: ctypes.c_void_p) -> None:
        if "mt_col_sum_add" not in self._kernels:
            self._compile_extra_timestep_kernels()
        vp = ctypes.sizeof(ctypes.c_void_p)
        self._launch_1d("mt_col_sum_add", d, [
            (ctypes.c_int32(N), 4), (ctypes.c_int32(d), 4),
            (ctypes.c_void_p(b_mat), vp), (ctypes.c_void_p(b_out), vp),
        ])

    def _copy_buf(self, n: int, b_src: ctypes.c_void_p, b_dst: ctypes.c_void_p) -> None:
        if "mt_copy_buf" not in self._kernels:
            self._compile_extra_timestep_kernels()
        vp = ctypes.sizeof(ctypes.c_void_p)
        self._launch_1d("mt_copy_buf", n, [
            (ctypes.c_int32(n), 4), (ctypes.c_void_p(b_src), vp), (ctypes.c_void_p(b_dst), vp),
        ])

    def _compile_extra_timestep_kernels(self) -> None:
        extra = r"""
        __kernel void mt_copy_buf(
            const int total, __global const float* src, __global float* dst
        ) {
            int gid = get_global_id(0);
            if (gid < total) dst[gid] = src[gid];
        }
        __kernel void mt_extract_t(
            const int S, const int L, const int d, const int t,
            __global const float* src, __global float* dst
        ) {
            int gid = get_global_id(0);
            if (gid >= S * d) return;
            int k = gid % d;
            int s = gid / d;
            dst[gid] = src[(s * L + t) * d + k];
        }
        __kernel void mt_add_t(
            const int S, const int L, const int d, const int t,
            __global const float* src, __global float* dst
        ) {
            int gid = get_global_id(0);
            if (gid >= S * d) return;
            int k = gid % d;
            int s = gid / d;
            dst[(s * L + t) * d + k] += src[gid];
        }
        __kernel void mt_add_row_bias(
            const int total, const int d,
            __global float* mat, __global const float* bias
        ) {
            int gid = get_global_id(0);
            if (gid >= total) return;
            mat[gid] += bias[gid % d];
        }
        __kernel void mt_col_sum_add(
            const int N, const int d,
            __global const float* mat, __global float* out
        ) {
            int k = get_global_id(0);
            if (k >= d) return;
            float acc = 0.0f;
            for (int r = 0; r < N; ++r) acc += mat[r * d + k];
            out[k] += acc;
        }
        inline float mt_drop_scale(uint idx, uint seed, float drop_p, float inv_keep) {
            uint x = idx ^ (seed * 0x9E3779B9u);
            x ^= x >> 16;
            x *= 0x85EBCA6Bu;
            x ^= x >> 13;
            x *= 0xC2B2AE35u;
            x ^= x >> 16;
            float r = (float)(x & 0x00FFFFFFu) * (1.0f / 16777216.0f);
            return (r >= drop_p) ? inv_keep : 0.0f;
        }
        __kernel void mt_dropout_res_bias_add(
            const int N, const int d, const uint seed, const float drop_p, const float inv_keep,
            __global const float* res, __global const float* u, __global const float* bias,
            __global float* out
        ) {
            int gid = get_global_id(0);
            if (gid >= N * d) return;
            float m = mt_drop_scale((uint)gid, seed, drop_p, inv_keep);
            out[gid] = res[gid] + (u[gid] + bias[gid % d]) * m;
        }
        __kernel void mt_dropout_apply(
            const int total, const uint seed, const float drop_p, const float inv_keep,
            __global const float* inp, __global float* out
        ) {
            int gid = get_global_id(0);
            if (gid >= total) return;
            out[gid] = inp[gid] * mt_drop_scale((uint)gid, seed, drop_p, inv_keep);
        }
        __kernel void mt_grad_sum_sq(
            const int n, const int slot_off,
            __global const float* g, __global float* partials
        ) {
            int lid = get_local_id(0);
            int grp = get_group_id(0);
            int stride = get_num_groups(0) * 256;
            float acc = 0.0f;
            for (int i = grp * 256 + lid; i < n; i += stride) {
                float v = g[i];
                acc += v * v;
            }
            __local float smem[256];
            smem[lid] = acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = 128; off > 0; off >>= 1) {
                if (lid < off) smem[lid] += smem[lid + off];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lid == 0) partials[slot_off + grp] = smem[0];
        }
        __kernel void mt_compute_clip_scale(
            const int n_slots, const float grad_clip,
            __global const float* partials, __global float* out_scale
        ) {
            int lid = get_local_id(0);
            float acc = 0.0f;
            for (int i = lid; i < n_slots; i += 256) acc += partials[i];
            __local float smem[256];
            smem[lid] = acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int off = 128; off > 0; off >>= 1) {
                if (lid < off) smem[lid] += smem[lid + off];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lid == 0) {
                float norm = sqrt(fmax(smem[0], 0.0f));
                out_scale[0] = (norm > grad_clip) ? (grad_clip / norm) : 1.0f;
            }
        }
        __kernel void mt_adamw_clipped(
            const int n, const float lr_step, const float wd_scale,
            __global const float* clip_scale_buf,
            __global float* param, __global const float* grad,
            __global float* m_buf, __global float* v_buf
        ) {
            int gid = get_global_id(0);
            if (gid >= n) return;
            float g = grad[gid] * clip_scale_buf[0];
            float m = 0.9f * m_buf[gid] + 0.1f * g;
            float v = 0.999f * v_buf[gid] + 0.001f * g * g;
            m_buf[gid] = m;
            v_buf[gid] = v;
            param[gid] = param[gid] * wd_scale - lr_step * (m / (sqrt(v) + 1e-6f));
        }
        __kernel void mt_add_bias_silu_fwd(
            const int N, const int D,
            __global const float* x_pre, __global const float* bias,
            __global float* pre_out, __global float* out
        ) {
            int gid = get_global_id(0);
            if (gid >= N * D) return;
            float x = x_pre[gid] + bias[gid % D];
            float c = clamp(x, -30.0f, 30.0f);
            float sig = 1.0f / (1.0f + exp(-c));
            pre_out[gid] = x;
            out[gid] = x * sig;
        }
        __kernel void mt_silu_bwd(
            const int total,
            __global const float* dout, __global const float* x_pre,
            __global float* dpre
        ) {
            int gid = get_global_id(0);
            if (gid >= total) return;
            float x = x_pre[gid];
            float c = clamp(x, -30.0f, 30.0f);
            float sig = 1.0f / (1.0f + exp(-c));
            dpre[gid] = dout[gid] * sig * (1.0f + x * (1.0f - sig));
        }
        __kernel void mt_macro_step_fwd(
            const int B, const int d, const int p_step,
            __global const int* doc_p0, __global const int* doc_p1,
            __global const float* c_mat, __global const float* cx_u, __global const float* cx_g,
            __global const float* mh_u, __global const float* mh_g,
            __global float* h_cur, __global float* p_macro,
            __global float* u_mp, __global float* g_mp
        ) {
            int gid = get_global_id(0);
            if (gid >= B * d) return;
            int k = gid % d;
            int b = gid / d;
            int s = doc_p0[b] + p_step;
            if (s >= doc_p1[b]) return;
            float hp = (p_step == 1) ? 0.0f : h_cur[gid];
            int prev_idx = (s - 1) * d + k;
            float xp = c_mat[prev_idx];
            float u = tanh(cx_u[prev_idx] + mh_u[gid]);
            float cg = clamp(cx_g[prev_idx] + mh_g[gid], -30.0f, 30.0f);
            float g = 1.0f / (1.0f + exp(-cg));
            float hn = (1.0f - g) * hp + g * (xp + u);
            h_cur[gid] = hn;
            int cur_idx = s * d + k;
            p_macro[cur_idx] = hn;
            u_mp[cur_idx] = u;
            g_mp[cur_idx] = g;
        }
        __kernel void mt_zero_first_seg(
            const int S, const int d,
            __global const int* seg_has_prev, __global float* mat
        ) {
            int gid = get_global_id(0);
            if (gid >= S * d) return;
            int s = gid / d;
            if (!seg_has_prev[s]) mat[gid] = 0.0f;
        }
        __kernel void mt_auto_section_partition(
            const int B, const int d, const int max_sec_len, const float auto_th, const int use_plan,
            __global const int* doc_p0, __global const int* doc_p1,
            __global const float* c_mat, __global const float* plan_vec,
            __global int* seg_to_sec, __global int* sec_p_start, __global int* sec_p_end
        ) {
            int b = get_global_id(0);
            if (b >= B) return;
            int p0 = doc_p0[b];
            int p1 = doc_p1[b];
            for (int p = p0; p < p1; ++p) {
                sec_p_start[p] = 0;
                sec_p_end[p] = 0;
            }
            int g_id = p0;
            int st = p0;
            for (int p = p0; p < p1; ++p) {
                float surp = 0.0f;
                if (p > p0) {
                    int base_c = p * d;
                    int base_r = use_plan ? (p * d) : ((p - 1) * d);
                    float dot = 0.0f, nc = 0.0f, nr = 0.0f;
                    for (int k = 0; k < d; ++k) {
                        float cv = c_mat[base_c + k];
                        float rv = use_plan ? plan_vec[base_r + k] : c_mat[base_r + k];
                        dot += rv * cv;
                        nc += cv * cv;
                        nr += rv * rv;
                    }
                    float denom = fmax(sqrt(nc) * sqrt(nr), 1e-8f);
                    surp = clamp(1.0f - dot / denom, 0.0f, 2.0f);
                }
                seg_to_sec[p] = g_id;
                int cur_len = p - st + 1;
                if (cur_len >= max_sec_len || (p > st && surp > auto_th)) {
                    sec_p_start[g_id] = st;
                    sec_p_end[g_id] = p + 1;
                    g_id += 1;
                    st = p + 1;
                }
            }
            if (st < p1) {
                sec_p_start[g_id] = st;
                sec_p_end[g_id] = p1;
            }
        }
        __kernel void mt_gather_plan_q(
            const int N, const int d,
            __global const int* q_seg, __global const float* plan_vec, __global float* plan_q
        ) {
            int gid = get_global_id(0);
            if (gid >= N * d) return;
            int k = gid % d;
            int q = gid / d;
            plan_q[gid] = plan_vec[q_seg[q] * d + k];
        }
        __kernel void mt_td_anchor_fwd(
            const int N, const int d,
            __global const int* q_seg, __global const int* q_doc_p0,
            __global const float* s_init,
            __global const float* u_pre, __global const float* b_td_s,
            __global const float* g_pre, __global const float* b_td_g,
            __global float* u_out, __global float* g_out, __global float* s_out
        ) {
            int gid = get_global_id(0);
            if (gid >= N * d) return;
            int k = gid % d;
            int q = gid / d;
            float u = tanh(u_pre[gid] + b_td_s[k]);
            float cg = clamp(g_pre[gid] + b_td_g[k], -30.0f, 30.0f);
            float g = 1.0f / (1.0f + exp(-cg));
            u_out[gid] = u;
            g_out[gid] = g;
            s_out[gid] = (q_seg[q] > q_doc_p0[q]) ? (s_init[gid] + g * u) : s_init[gid];
        }
        __kernel void mt_td_anchor_bwd(
            const int N, const int d,
            __global const int* q_seg, __global const int* q_doc_p0,
            __global const float* ds, __global const float* u_td, __global const float* g_td,
            __global float* da_td, __global float* dz_td
        ) {
            int gid = get_global_id(0);
            if (gid >= N * d) return;
            int q = gid / d;
            if (q_seg[q] > q_doc_p0[q]) {
                float dsv = ds[gid];
                float u = u_td[gid];
                float g = g_td[gid];
                da_td[gid] = dsv * g * (1.0f - u * u);
                dz_td[gid] = dsv * u * g * (1.0f - g);
            } else {
                da_td[gid] = 0.0f;
                dz_td[gid] = 0.0f;
            }
        }
        __kernel void mt_dplan_seg_reduce(
            const int S, const int d,
            __global const int* seg_has_prev,
            __global const int* seg_q_start, __global const int* seg_q_end,
            __global const float* dplan_q, __global float* dplan_vec
        ) {
            int gid = get_global_id(0);
            if (gid >= S * d) return;
            int k = gid % d;
            int s = gid / d;
            if (!seg_has_prev[s]) {
                dplan_vec[gid] = 0.0f;
                return;
            }
            int q0 = seg_q_start[s];
            int q1 = seg_q_end[s];
            float acc = 0.0f;
            for (int q = q0; q < q1; ++q) acc += dplan_q[q * d + k];
            dplan_vec[gid] = acc;
        }
        __kernel void mt_macro_cos_bwd(
            const int S, const int d, const float macro_w,
            __global const int* seg_has_prev, __global const float* seg_macro_w,
            __global const float* plan_vec, __global const float* c_mat,
            __global float* dplan_vec, __global float* macro_losses
        ) {
            int s = get_global_id(0);
            if (s >= S) return;
            if (!seg_has_prev[s]) {
                macro_losses[s] = 0.0f;
                return;
            }
            int base = s * d;
            float na = 0.0f, nb = 0.0f, dot = 0.0f;
            for (int k = 0; k < d; ++k) {
                float a = plan_vec[base + k];
                float b = c_mat[base + k];
                na += a * a;
                nb += b * b;
                dot += a * b;
            }
            float an = fmax(sqrt(na), 1e-8f);
            float bn = fmax(sqrt(nb), 1e-8f);
            float cos_v = dot / (an * bn);
            float sw = macro_w * seg_macro_w[s];
            macro_losses[s] = sw * (1.0f - cos_v);
            float inv_an = 1.0f / an;
            float inv_bn = 1.0f / bn;
            for (int k = 0; k < d; ++k) {
                float a_hat = plan_vec[base + k] * inv_an;
                float b_hat = c_mat[base + k] * inv_bn;
                dplan_vec[base + k] += -sw * (b_hat - cos_v * a_hat) * inv_an;
            }
        }
        __kernel void mt_macro_step_bwd(
            const int B, const int d, const int p_step,
            __global const int* doc_p0, __global const int* doc_p1,
            __global const float* c_mat, __global const float* p_macro,
            __global const float* u_mp, __global const float* g_mp,
            __global const float* dp_macro, __global const float* dh_next,
            __global float* x_prev_out, __global float* h_prev_out,
            __global float* dpre_u_out, __global float* dpre_g_out,
            __global float* dc_mat, __global float* dh_direct_out
        ) {
            int gid = get_global_id(0);
            if (gid >= B * d) return;
            int k = gid % d;
            int b = gid / d;
            int s = doc_p0[b] + p_step;
            if (s >= doc_p1[b]) {
                x_prev_out[gid] = 0.0f;
                h_prev_out[gid] = 0.0f;
                dpre_u_out[gid] = 0.0f;
                dpre_g_out[gid] = 0.0f;
                dh_direct_out[gid] = dh_next[gid];
                return;
            }
            int cur_idx = s * d + k;
            int prev_idx = (s - 1) * d + k;
            float dht = dp_macro[cur_idx] + dh_next[gid];
            float xp = c_mat[prev_idx];
            float hp = (p_step == 1) ? 0.0f : p_macro[prev_idx];
            float u = u_mp[cur_idx];
            float g = g_mp[cur_idx];
            x_prev_out[gid] = xp;
            h_prev_out[gid] = hp;
            dpre_u_out[gid] = dht * g * (1.0f - u * u);
            dpre_g_out[gid] = dht * (xp + u - hp) * g * (1.0f - g);
            dc_mat[prev_idx] += dht * g;
            dh_direct_out[gid] = dht * (1.0f - g);
        }
        __kernel void mt_macro_add_dc_prev(
            const int B, const int d, const int p_step,
            __global const int* doc_p0, __global const int* doc_p1,
            __global const float* dx_prev, __global float* dc_mat
        ) {
            int gid = get_global_id(0);
            if (gid >= B * d) return;
            int k = gid % d;
            int b = gid / d;
            int s = doc_p0[b] + p_step;
            if (s < doc_p1[b]) {
                dc_mat[(s - 1) * d + k] += dx_prev[gid];
            }
        }
        """
        prog = self._compile_program(extra)
        for name in (
            "mt_copy_buf", "mt_extract_t", "mt_add_t", "mt_add_row_bias", "mt_col_sum_add",
            "mt_dropout_res_bias_add", "mt_dropout_apply",
            "mt_grad_sum_sq", "mt_compute_clip_scale", "mt_adamw_clipped",
            "mt_add_bias_silu_fwd", "mt_silu_bwd",
            "mt_macro_step_fwd", "mt_zero_first_seg", "mt_auto_section_partition",
            "mt_gather_plan_q", "mt_td_anchor_fwd", "mt_td_anchor_bwd",
            "mt_dplan_seg_reduce", "mt_macro_cos_bwd", "mt_macro_step_bwd", "mt_macro_add_dc_prev",
        ):
            err = ctypes.c_int32(0)
            k = self._ocl.clCreateKernel(prog, name.encode("ascii"), ctypes.byref(err))
            if err.value != 0 or not k:
                raise RuntimeError(f"clCreateKernel({name}) failed: {err.value}")
            self._kernels[name] = k
        self._extra_prog = prog


_CACHED_GPU_TRAINER: Optional[MemoryTreeGPUTrainer] = None


def get_memory_tree_gpu_trainer() -> Optional[MemoryTreeGPUTrainer]:
    """Return a cached process-wide OpenCL ``MemoryTreeGPUTrainer`` if available."""
    global _CACHED_GPU_TRAINER
    if _CACHED_GPU_TRAINER is not None:
        return _CACHED_GPU_TRAINER
    try:
        _CACHED_GPU_TRAINER = MemoryTreeGPUTrainer()
        return _CACHED_GPU_TRAINER
    except Exception:
        return None
