"""Profile the actual V4096 continuation batch and its output projection kernels."""

import argparse
from collections import defaultdict
import ctypes as ct
import gzip
import json
import pickle
from pathlib import Path
from time import perf_counter

from eval_future_observation_training import CHECKPOINT, ROOT, StructuralSubstrateBundle, encode, np


BASE = ROOT / "results/ssm_training_check"
MODEL = BASE / "v4096_scale_160m/ssm_covered_160m.pkl.gz"


def profile_ingest(model, tokens, chunks, start=6, stop=14):
    gpu = model._gpu
    ocl = gpu._ocl
    device = ct.c_void_p()
    ocl.clGetCommandQueueInfo.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    if ocl.clGetCommandQueueInfo(gpu._queue, 0x1091, ct.sizeof(device), ct.byref(device), None):
        raise RuntimeError("failed to locate the OpenCL queue device")
    err = ct.c_int32()
    profiled = ocl.clCreateCommandQueue(gpu._ctx, device, 2, ct.byref(err))
    if err.value or not profiled:
        raise RuntimeError("cannot create a profiling queue")
    ocl.clGetEventProfilingInfo.argtypes = [ct.c_void_p, ct.c_uint32, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    ocl.clReleaseEvent.argtypes = [ct.c_void_p]
    ocl.clReleaseCommandQueue.argtypes = [ct.c_void_p]
    labels = {handle: name[3:] for name, handle in vars(gpu).items() if name.startswith("_k_") and handle}
    buffers = model._gpu_bufs
    output = {buffers["logits"]: "output_logits", buffers["g_W_out"]: "output_weight_grad",
              buffers["dS_out_all"]: "output_state_grad"}
    events, index, projection = [], 0, ""
    step, enqueue, sgemm, queue = model._gpu_bptt_step, ocl.clEnqueueNDRangeKernel, gpu.launch_sgemm, gpu._queue
    profile_seconds = 0.0

    def track(queue_id, kernel, *args):
        event = ct.c_void_p()
        result = enqueue(queue_id, kernel, *args[:-1], ct.byref(event))
        if result == 0:
            label = labels.get(kernel, "other")
            events.append((projection if label in ("sgemm", "sgemm_wide") else label, event))
        return result

    def gemm(m, n, k, a, b, target, **kwargs):
        nonlocal projection
        projection = output.get(target, f"other_sgemm {m}x{n}x{k} a{int(kwargs.get('transA', False))}b{int(kwargs.get('transB', False))}")
        return sgemm(m, n, k, a, b, target, **kwargs)

    def batch(*args, **kwargs):
        nonlocal index, profile_seconds
        if index == start:
            gpu.finish()
            gpu._queue = profiled
            ocl.clEnqueueNDRangeKernel = track
            gpu.launch_sgemm = gemm
            profile_seconds = perf_counter()
        if index == stop:
            gpu.finish()
            profile_seconds = perf_counter() - profile_seconds
            gpu._queue = queue
            ocl.clEnqueueNDRangeKernel = enqueue
            gpu.launch_sgemm = sgemm
        index += 1
        return step(*args, **kwargs)

    model._gpu_bptt_step = batch
    began = perf_counter()
    original = model.total_tokens_trained
    try:
        model.ingest_chunk(tokens, chunk_ids=chunks, total_steps_hint=3888, log_every=50)
        seconds = perf_counter() - began
        if index <= stop:
            raise RuntimeError("profiling slab did not contain enough updates")
        elapsed = defaultdict(float)
        for label, event in events:
            timestamps = [ct.c_uint64(), ct.c_uint64()]
            for key, stamp in zip((0x1282, 0x1283), timestamps):
                if ocl.clGetEventProfilingInfo(event, key, 8, ct.byref(stamp), None):
                    raise RuntimeError(f"could not read profiling event for {label}")
            elapsed[label] += (timestamps[1].value - timestamps[0].value) / 1e6 / (stop - start)
        return {"positions": model.total_tokens_trained - original, "seconds": seconds,
                "milliseconds_per_profiled_step": profile_seconds * 1000 / (stop - start),
                "kernel_ms_per_step": dict(sorted(elapsed.items(), key=lambda pair: -pair[1]))}
    finally:
        if gpu._queue == profiled:
            gpu.finish()
        gpu._queue = queue
        ocl.clEnqueueNDRangeKernel = enqueue
        gpu.launch_sgemm = sgemm
        del model._gpu_bptt_step
        for _, event in events:
            ocl.clReleaseEvent(event)
        ocl.clReleaseCommandQueue(profiled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chars", type=int, default=4_000_000)
    parser.add_argument("--wide-sgemm", action="store_true")
    parser.add_argument("--snapshot", type=Path, help="save post-slab parameters for the parity comparison")
    args = parser.parse_args()
    bundle = StructuralSubstrateBundle.load(str(CHECKPOINT))
    cm = bundle.chunk_memory
    tail = cm.max_chunk_len - 1
    ids = encode(ROOT.parent / "data/wiki_zhihu/corpus.txt", bundle, 160_000_000 - tail, args.chars + tail)
    chunks = cm.match_stream_chunks(ids)[tail:]
    with gzip.open(MODEL, "rb") as stream:
        model = pickle.load(stream)
    model.lr, model.min_lr_ratio = 0.0003, 2 / 3
    if not model._ensure_gpu_trainer(model.batch_streams, model.bptt_len):
        raise RuntimeError("V4096 profiling requires OpenCL")
    if args.wide_sgemm and not model._gpu._k_sgemm_wide:
        raise RuntimeError("wide SGEMM could not be created")
    model._gpu.wide_sgemm = args.wide_sgemm
    try:
        result = profile_ingest(model, np.ascontiguousarray(ids[tail:]), np.ascontiguousarray(chunks))
        result.update(ktok_s=result["positions"] / result["seconds"] / 1000, last_loss=model.last_loss_,
                      batch=model.batch_streams, bptt=model.bptt_len, hidden=model.hidden_dim, vocab=model.vocab_size,
                      wide_sgemm=args.wide_sgemm)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        if args.snapshot:
            np.savez(args.snapshot, **{name: getattr(model, name + "_") for name in model._param_names})
        print(json.dumps(result), flush=True)
    finally:
        model.close_gpu()


if __name__ == "__main__":
    main()
