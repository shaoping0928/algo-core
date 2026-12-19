"""Dynamical RC / Integrator / Differentiator circuit field over the node graph.

Ported from ``core.legacy.memory.circuit_field.ElectronicCircuitNodeField``
into the ``core/arch`` node-graph layer:

- ``State`` (``φ``) stays purely raw ``obs`` (so ``RidgeWorldModel`` is never
  polluted by collinear memory coordinates).
- Each surface/feature node ``i`` in ``NodeBank`` maintains per-node learnable
  resistance ``R[i]`` and capacitance ``C[i]``, short-term capacitor potential
  ``v_cap[i]``, slow low-pass integrator ``v_int[i]``, high-pass differentiator
  ``v_diff[i] = v_cap[i] - v_int[i]``, and nonlinear output ``v_out[i]``.
- Optional coupling from ``EdgeBank`` spreads capacitor activation across
  associated nodes.
- Optional OpenCL GPU acceleration via ``OpenCLAccelerator`` for batched
  evaluation (with automatic NumPy CPU fallback and pickle safety).
"""
from __future__ import annotations

import numpy as np


_SHARED_OCL = None
_SHARED_OCL_CHECKED = False


def _load_opencl_accelerator():
    global _SHARED_OCL, _SHARED_OCL_CHECKED
    if _SHARED_OCL_CHECKED:
        return _SHARED_OCL
    _SHARED_OCL_CHECKED = True
    try:
        from core.legacy.compute.opencl_gpu import OpenCLAccelerator
        acc = OpenCLAccelerator()
        _SHARED_OCL = acc if acc.available else None
    except Exception:
        _SHARED_OCL = None
    return _SHARED_OCL


class ParallelRC:
    """Independent per-node trace driven by raw inputs, without edge feedback.

    Multiplying C by scale slows the discharge and reduces the pulse by the
    same factor, preserving the steady response to a constant drive. Scale 1
    duplicates an uncoupled capacitor, including its first-step convention.
    """

    def __init__(self, n_nodes: int, scale: float):
        if not np.isfinite(scale) or scale < 1.:
            raise ValueError("trace_scale must be finite and at least 1")
        self.scale = float(scale)
        self.value = np.zeros(n_nodes, dtype=np.float32)

    def coefficients(self, field):
        c = np.maximum(field.C.astype(np.float32), 1e-4) * self.scale
        r = np.maximum(field.R.astype(np.float32), 1e-4)
        return np.maximum(1. - field.dt / (r * c), 0.), field.dt / c

    def advance(self, drive, previous, coefficients):
        if previous is None:
            return drive / self.scale
        decay, gain = coefficients
        return decay * previous + gain * drive


class NodeCircuitField:
    """Per-node RC + Integrator + Differentiator field over ``NodeBank``."""

    def __init__(
        self,
        n_nodes: int,
        *,
        dt: float = 0.25,
        init_resistance: float = 4.0,
        init_capacitance: float = 2.5,
        alpha_int: float = 0.12,
        w_cap: float = 0.60,
        w_int: float = 0.25,
        w_diff: float = 0.35,
        coupling_gain: float = 0.15,
        r_min: float = 0.8,
        r_max: float = 16.0,
        c_min: float = 0.6,
        c_max: float = 8.0,
        use_gpu: bool = False,
        gpu_min_batch: int = 1024,
    ) -> None:
        self.n_nodes = max(int(n_nodes), 1)
        self.dt = float(dt)
        self.alpha_int = float(np.clip(alpha_int, 1e-4, 1.0))
        self.w_cap = float(w_cap)
        self.w_int = float(w_int)
        self.w_diff = float(w_diff)
        self.coupling_gain = float(coupling_gain)
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self.c_min = float(c_min)
        self.c_max = float(c_max)
        self.use_gpu = bool(use_gpu)
        self.gpu_min_batch = max(int(gpu_min_batch), 1)

        self.R = np.full(self.n_nodes, float(init_resistance), dtype=float)
        self.C = np.full(self.n_nodes, float(init_capacitance), dtype=float)
        self.v_cap = np.zeros(self.n_nodes, dtype=float)
        self.v_int = np.zeros(self.n_nodes, dtype=float)
        self.v_diff = np.zeros(self.n_nodes, dtype=float)
        self.v_out = np.zeros(self.n_nodes, dtype=float)
        self._initialized = False

        self.gpu = _load_opencl_accelerator() if self.use_gpu else None
        self.backend = (
            f"opencl:{self.gpu.device_name}" if self.gpu is not None else "cpu"
        )
        self._gpu_cache: dict = {}

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["gpu"] = None
        state["_gpu_cache"] = {}
        state["backend"] = "cpu"
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self.gpu = _load_opencl_accelerator() if getattr(self, "use_gpu", False) else None
        self.backend = (
            f"opencl:{self.gpu.device_name}" if self.gpu is not None else "cpu"
        )
        self._gpu_cache = {}

    def _release_gpu(self) -> None:
        if self.gpu is not None and self._gpu_cache:
            for key in ("b_r", "b_c", "b_iin", "b_vc", "b_vi", "b_vd", "b_vo"):
                buf = self._gpu_cache.get(key)
                if buf is not None:
                    self.gpu.release_buffer(buf)
        self._gpu_cache = {}

    def __del__(self) -> None:
        try:
            self._release_gpu()
        except Exception:
            pass

    def reset(self) -> None:
        """Reset transient circuit potentials at episode boundaries."""
        self.v_cap.fill(0.0)
        self.v_int.fill(0.0)
        self.v_diff.fill(0.0)
        self.v_out.fill(0.0)
        self._initialized = False

    def snapshot(self) -> np.ndarray:
        """Return interleaved ``[vc0, vi0, vd0, vo0, ...]`` derived-node values."""
        out = np.empty(4 * self.n_nodes, dtype=float)
        out[0::4] = self.v_cap
        out[1::4] = self.v_int
        out[2::4] = self.v_diff
        out[3::4] = self.v_out
        return out

    def _node_drive(self, states: np.ndarray, nodes) -> np.ndarray:
        """Reduce each node's slice in ``states`` to a scalar node drive."""
        n = len(states)
        drive = np.zeros((n, len(nodes)), dtype=float)
        for idx, node in enumerate(nodes):
            if not getattr(node, "active", True):
                continue
            local = states[:, node.slice]
            drive[:, idx] = (
                local[:, 0] if local.shape[1] == 1 else np.mean(local, axis=1)
            )
        return drive

    def coupling_rows(self, nodes, edge_bank):
        """Sparse incoming conductances, shared by planning and sequence rollout."""
        indices = {int(node.id): i for i, node in enumerate(nodes) if node.active}
        rows = [{} for _ in nodes]
        for src, dst, edge in edge_bank.directed_links():
            i, j = indices.get(src), indices.get(dst)
            if i is not None and j is not None and i != j:
                rows[j][i] = rows[j].get(i, 0.) + edge.sign * float(edge.weight)

        # The incoming term in advance_batch is dt/C * sum(w * cap).
        # Keep it strictly below the local leak, including clipped decay.
        # Using the weaker endpoint preserves reciprocal conductance.
        degree = np.array([sum(map(abs, row.values())) for row in rows])
        leak = np.minimum(1. / np.maximum(self.R, 1e-4),
                          np.maximum(self.C, 1e-4) / max(self.dt, 1e-12))
        scale = np.minimum(abs(self.coupling_gain), .8 * leak) / np.maximum(1., degree)
        sign = np.sign(self.coupling_gain)
        for j, row in enumerate(rows):
            for i in row:
                row[i] *= sign * min(scale[i], scale[j])
        return rows

    def coupling_matrix(self, nodes, edge_bank=None):
        """Freeze node-to-node conduction for one plan, never its potentials."""
        if edge_bank is None or not self.coupling_gain:
            return None
        weights = np.zeros((len(nodes), len(nodes)), dtype=float)
        for j, row in enumerate(self.coupling_rows(nodes, edge_bank)):
            for i, weight in row.items():
                weights[i, j] = weight
        return weights

    def advance_batch(self, states, nodes, previous, coupling=None):
        """One independent step per row from interleaved parent snapshots."""
        drive = self._node_drive(np.asarray(states, dtype=float), nodes)
        n, m = drive.shape
        if m != self.n_nodes:
            raise ValueError("circuit node count does not match layout")
        if previous is None:
            vc = vi = drive
        else:
            previous = np.asarray(previous, dtype=float)
            if previous.shape != (n, 4*m):
                raise ValueError("expected one circuit snapshot per parent")
            cap = previous[:, 0::4]
            if coupling is not None:
                drive += cap @ coupling
            c = np.maximum(self.C, 1e-4)
            decay = np.maximum(1. - self.dt / (np.maximum(self.R, 1e-4) * c), 0.)
            vc = decay * cap + (self.dt / c) * drive
            vi = (1. - self.alpha_int) * previous[:, 1::4] + self.alpha_int * vc
        vd = vc - vi
        out = np.tanh(self.w_cap * vc + self.w_int * vi + self.w_diff * vd)
        block = np.stack((vc, vi, vd, out), axis=2)
        for i, node in enumerate(nodes):
            if not node.active:
                block[:, i, :] = 0.
        return block.reshape(n, 4*m)

    def step(self, state_vec: np.ndarray, nodes, edge_bank=None) -> None:
        """Advance the committed circuit with the same dynamics as a branch."""
        previous = self.snapshot()[None] if self._initialized else None
        row = self.advance_batch(
            np.asarray(state_vec).reshape(1, -1), nodes, previous,
            self.coupling_matrix(nodes, edge_bank),
        )[0]
        self.v_cap[:], self.v_int[:] = row[0::4], row[1::4]
        self.v_diff[:], self.v_out[:] = row[2::4], row[3::4]
        self._initialized = True

    def adapt_rc(self, node_errors: np.ndarray, *, lr: float = 0.005) -> None:
        """Adapt per-node ``(R, C)`` from prediction error magnitudes."""
        err = np.asarray(node_errors, dtype=float).reshape(-1)
        count = min(len(err), self.n_nodes)
        if count == 0:
            return
        mag = np.clip(np.abs(err[:count]), 0.0, 2.0)
        target_r = self.r_max - (self.r_max - self.r_min) * np.clip(mag, 0.0, 1.0)
        target_c = self.c_max - (self.c_max - self.c_min) * np.clip(mag, 0.0, 1.0)
        self.R[:count] = np.clip(
            (1.0 - lr) * self.R[:count] + lr * target_r, self.r_min, self.r_max,
        )
        self.C[:count] = np.clip(
            (1.0 - lr) * self.C[:count] + lr * target_c, self.c_min, self.c_max,
        )

    def _eval_gpu(self, drive: np.ndarray, count: int):
        n = len(drive)
        g = self.gpu
        if (
            self._gpu_cache.get("batch") != n
            or self._gpu_cache.get("count") != count
        ):
            self._release_gpu()
            z = np.zeros((n, count), dtype=np.float32)
            self._gpu_cache = {
                "batch": n,
                "count": count,
                "b_r": g.create_buffer_from_array(np.ascontiguousarray(self.R[:count], dtype=np.float32), read_only=True),
                "b_c": g.create_buffer_from_array(np.ascontiguousarray(self.C[:count], dtype=np.float32), read_only=True),
                "b_iin": g.create_buffer_from_array(z),
                "b_vc": g.create_buffer_from_array(z),
                "b_vi": g.create_buffer_from_array(z),
                "b_vd": g.create_buffer_from_array(z),
                "b_vo": g.create_buffer_from_array(z),
            }
        else:
            g.write_buffer(self._gpu_cache["b_r"], np.ascontiguousarray(self.R[:count], dtype=np.float32))
            g.write_buffer(self._gpu_cache["b_c"], np.ascontiguousarray(self.C[:count], dtype=np.float32))
        vc_in = np.broadcast_to(self.v_cap[:count].astype(np.float32), (n, count)).copy()
        vi_in = np.broadcast_to(self.v_int[:count].astype(np.float32), (n, count)).copy()
        g.write_buffer(self._gpu_cache["b_iin"], np.ascontiguousarray(drive[:, :count], dtype=np.float32))
        g.write_buffer(self._gpu_cache["b_vc"], vc_in)
        g.write_buffer(self._gpu_cache["b_vi"], vi_in)
        g.launch_circuit_step(
            n * count, count,
            self.dt, self.alpha_int, self.w_cap, self.w_int, self.w_diff,
            self._gpu_cache["b_iin"], self._gpu_cache["b_r"], self._gpu_cache["b_c"],
            self._gpu_cache["b_vc"], self._gpu_cache["b_vi"],
            self._gpu_cache["b_vd"], self._gpu_cache["b_vo"],
            sync=True,
        )
        vc_out = np.empty((n, count), dtype=np.float32)
        vi_out = np.empty((n, count), dtype=np.float32)
        vd_out = np.empty((n, count), dtype=np.float32)
        vo_out = np.empty((n, count), dtype=np.float32)
        g.read_buffer(self._gpu_cache["b_vc"], vc_out)
        g.read_buffer(self._gpu_cache["b_vi"], vi_out)
        g.read_buffer(self._gpu_cache["b_vd"], vd_out)
        g.read_buffer(self._gpu_cache["b_vo"], vo_out)
        return vc_out.astype(float), vi_out.astype(float), vd_out.astype(float), vo_out.astype(float)

    def eval_batch(self, states: np.ndarray, nodes) -> np.ndarray:
        """Stateless batched ``[v_cap, v_int, v_diff, v_out]`` per node."""
        states = np.asarray(states, dtype=float)
        n = len(states)
        m = len(nodes)
        if n == 0 or m == 0:
            return np.zeros((n, 4 * m), dtype=float)
        drive = self._node_drive(states, nodes)
        count = min(m, self.n_nodes)
        if self._initialized:
            if self.gpu is not None and n >= self.gpu_min_batch:
                vc, vi, vd, vout = self._eval_gpu(drive, count)
            else:
                r = np.maximum(self.R[:count], 1e-4)[None, :]
                c = np.maximum(self.C[:count], 1e-4)[None, :]
                decay = np.maximum(1.0 - self.dt / (r * c), 0.0)
                inv_c = self.dt / c
                vc = decay * self.v_cap[:count][None, :] + inv_c * drive[:, :count]
                vi = (
                    (1.0 - self.alpha_int) * self.v_int[:count][None, :]
                    + self.alpha_int * vc
                )
                vd = vc - vi
                vout = np.tanh(self.w_cap * vc + self.w_int * vi + self.w_diff * vd)
        else:
            vc = drive[:, :count]
            vi = drive[:, :count]
            vd = vc - vi
            vout = np.tanh(self.w_cap * vc + self.w_int * vi + self.w_diff * vd)
        out = np.zeros((n, 4 * m), dtype=float)
        for idx in range(count):
            if not getattr(nodes[idx], "active", True):
                continue
            base = 4 * idx
            out[:, base] = vc[:, idx]
            out[:, base + 1] = vi[:, idx]
            out[:, base + 2] = vd[:, idx]
            out[:, base + 3] = vout[:, idx]
        return out
