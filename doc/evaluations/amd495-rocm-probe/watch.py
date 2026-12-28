"""CPython 3.12+ return events. Installed only inside a disposable test container."""
import json
import os
import sys
import time


def start():
    if not os.path.basename(os.getcwd()).startswith("worker-"):
        return
    monitor = sys.monitoring
    if any(monitor.get_tool(i) == "amd495-check" for i in (3, 4)):
        return
    number = next(i for i in (3, 4) if monitor.get_tool(i) is None)
    monitor.use_tool_id(number, "amd495-check")
    targets = {
        "StrixMoe.forward": "/kernels/qwen4_rocm/ops.py",
        "hc_norm": "/kernels/qwen4_rocm/ops.py",
        "gdn_output_gate": "/kernels/qwen4_rocm/ops.py",
        "paged_sparse_gqa": "/kernels/qwen4_rocm/ops.py",
        "lookup_ple": "/kernels/qwen4_rocm/ple.py",
        "paged_index_score": "/kernels/qwen4_rocm/qsa.py",
        "VerifyGraphPlan.run": "/core/plan/graph.py",
        "VerifyGraphPlan.run_dev": "/core/plan/graph.py",
    }
    marker = "/work/active-request"

    def observe(code, offset, value):
        key = code.co_qualname
        if key not in targets or not code.co_filename.endswith(targets[key]):
            return monitor.DISABLE
        if value is None or not os.path.isfile(marker):
            return
        tensor = value[0] if key.startswith("VerifyGraphPlan.") else value
        if not getattr(tensor, "is_cuda", False) or not tensor.numel():
            return
        try:
            with open(marker) as stream:
                tag = stream.read().strip()
        except FileNotFoundError:
            return
        if tag:
            event = dict(tag=tag, op=key, file=code.co_filename, shape=list(tensor.shape),
                         device=str(tensor.device), pid=os.getpid(), ns=time.monotonic_ns())
            print("AMD495_EVENT " + json.dumps(event, sort_keys=True), file=sys.stderr, flush=True)

    monitor.register_callback(number, monitor.events.PY_RETURN, observe)
    monitor.set_events(number, monitor.events.PY_RETURN)
    print("AMD495_MONITOR", os.getpid(), file=sys.stderr, flush=True)


start()
