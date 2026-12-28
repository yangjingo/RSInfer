"""Run one arm inside an isolated AMD container. No GitHub operations here."""
import collections
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import sysconfig
import time
import tomllib
import urllib.request

WORK = Path("/work")
E = WORK / "evidence"
AMD = Path("/src")
CORE = Path("/core")
PKG = AMD / "deploy/packages"
REG = Path("/registry")
TGT = "kernels-qwen4-rocm"
MODEL = "Qwen4-35B-A3B-FP8"
WANTED = {"qwen4", "kernels-qwen4", TGT, "kernels-reference", "layers-common", "layers-std",
          "policy-fcfs", "policy-prefill-first", "state-gdn-slots", "state-kv-paged"}
PHASES = ("prefill", "decode", "graph")
REQUIRED = {"StrixMoe.forward", "hc_norm", "gdn_output_gate", "paged_sparse_gqa", "lookup_ple"}


def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def save(name, obj):
    (E / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return obj


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def run(name, argv, cwd, rc=0):
    argv = list(map(str, argv))
    print(name, shlex.join(argv), flush=True)
    with (E / (name + ".stderr")).open("w") as err:
        p = subprocess.run(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=err, text=True)
    output = p.stdout
    if name in ("core-probe", "deploy-probe", "hc") and p.returncode == 0:
        (E / (name + ".stdout")).write_text(output)
        output = output.strip().splitlines()[-1] + "\n"
    (E / (name + ".json")).write_text(output)
    with (E / "commands.jsonl").open("a") as f:
        print(json.dumps(dict(name=name, cwd=str(cwd), argv=argv, rc=p.returncode)), file=f)
    check(p.returncode == rc, f"{name}: expected {rc}, got {p.returncode}. See JSON and stderr.")
    return json.loads(output)


def probe():
    sys.path.insert(0, os.getcwd())
    import torch
    import triton
    import strix
    from deploy.pkg import env
    check(Path(env.__file__).resolve() == Path.cwd() / "deploy/pkg/env.py", env.__file__)
    check(torch.version.hip and torch.cuda.is_available() and torch.cuda.device_count() == 1, "Need one HIP GPU")
    check(hasattr(strix, "_C") and hasattr(torch.ops.strix, "moe_fp8_run"), "libstrix ABI unavailable")
    props = torch.cuda.get_device_properties(0)
    raw = str(getattr(props, "gcnArchName", ""))
    pair = torch.cuda.get_device_capability(0)
    check(raw.split(":")[0] == "gfx1151", f"Unexpected gcnArchName={raw!r}")
    profile = env.probe_environment(extra_runtimes_to_probe=("strix", "triton"))
    check({"strix", "triton"} <= profile.runtimes, "Runtime discovery failed")
    print(json.dumps(dict(python=sys.version.split()[0], torch=str(torch.__version__), hip=str(torch.version.hip),
                          triton=str(triton.__version__), strix=str(strix.__file__), gpu=props.name,
                          cu=props.multi_processor_count, gcnArchName=raw, capability=pair,
                          device=profile.device, arch=profile.arch, cuda_version=profile.cuda_version,
                          runtimes=sorted(profile.runtimes), env_sha256=sha(Path(env.__file__)))))


def fingerprint(packages):
    check(len(packages) == len(WANTED) and {p["name"] for p in packages} == WANTED, "Unexpected package set")
    check(all(p["digest"] for p in packages), "Missing package digest")
    return {p["name"]: [p["version"], sorted(p["units"]), p["digest"]] for p in packages}


def positive(d):
    check(d["ok"] and not d["errors"] and " device=cuda/gfx1151 " in d["profile"], str(d)[:300])
    check({p["name"] for p in d["packages"]} == WANTED and len(d["packages"]) == 10, "Expected ten packages")
    check(not any(p["package"] == TGT for p in d["skipped_recommends"]), "ROCm recommendation skipped")


def negative(d, sm, soft=False):
    reason = f"arch '{sm}' not in supported ['gfx1151']"
    check(d["ok"] is soft and f" device=cuda/{sm} " in d["profile"], "Wrong negative control")
    if soft:
        check(not d["errors"] and {p["name"] for p in d["packages"]} == WANTED - {TGT}
              and len(d["packages"]) == 9, "Unexpected recommendation")
    else:
        check(len(d["errors"]) == 1 and TGT in d["errors"][0] and reason in d["errors"][0], d["errors"])
    rows = d["skipped_recommends"] if soft else d["near_matches"]
    check(any(r["package"] == TGT and r["reasons"] == [reason] for r in rows), f"Not an arch-only failure: {rows}")


def installed(d, ws, name):
    positive(d["resolve"])
    check(d["ok"] and d["verify"]["ok"] and {g["gate"] for g in d["verify"]["gates"] if g["ok"]}
          >= {"gate0.layout", "gate1.check_tree"}, "Install gates failed")
    path = ws / "rsinfer.lock.toml"
    shutil.copyfile(path, E / (name + ".lock.toml"))
    lock = tomllib.loads(path.read_text())
    pt = lock["profile"]
    check((pt["device"], pt["arch"], pt["cuda_version"]) == ("cuda", "gfx1151", "")
          and {"strix", "triton"} <= set(pt["runtimes"]), pt)
    fp = fingerprint(lock["packages"])
    check(fp == fingerprint(d["lock"]["packages"]), "In-memory and on-disk lock differ")
    check("kernels.qwen4_rocm" in fp[TGT][1], "Unit not in lock")
    rel = Path("kernels/qwen4_rocm/unit.py")
    check(sha(ws / "engine" / rel) == sha(PKG / TGT / "units" / rel), "Installed unit differs")
    return fp


def package_arm(arm, sm):
    explicit = ["--arch", "gfx1151"] if arm in ("A", "D") else []
    overrides = ["--device", "cuda", *explicit, "--with-runtime", "strix", "--with-runtime", "triton"]
    triple = [str(PKG / n) for n in ("qwen4", "kernels-qwen4", TGT)]
    common = ["--offline", "--registry", REG, "--json"]
    registry = ["--registry", PKG]
    cmd = [sys.executable, "deploy/rsinfer.py", "pkg"]

    def cli(label, cwd, args, rc=0):
        return run(label, [*cmd, *args, *common], cwd, rc)

    expected = 1 if arm == "B" else 0
    soft = cli("recommend", CORE, ["resolve", "qwen4", *registry, *explicit])
    hard = cli("required", CORE, ["resolve", *triple, *overrides], expected)
    if expected:
        negative(soft, sm, True)
        negative(hard, sm)
    else:
        positive(soft)
        positive(hard)
    fps = []
    for label, cwd in (("core", CORE), ("deploy", AMD)):
        ws = WORK / ("ws-" + label)
        check(not ws.exists(), "Workspace must be fresh")
        data = cli(label, cwd, ["install", *triple, "--workspace", ws, "--mode", "copy", *overrides], expected)
        if expected:
            negative(data, sm)
            check(not (ws / "rsinfer.lock.toml").exists(), "Unexpected negative lock")
        else:
            fps.append(installed(data, ws, label))
    if expected:
        return {}
    if arm == "C":
        # No --device, --arch or --with-runtime. Let the recommendation select the provider.
        ws = WORK / "recommended"
        auto = cli("recommended-install", CORE, ["install", "qwen4", *registry, "-w", ws, "--mode", "copy"])
        fps.append(installed(auto, ws, "recommended"))
        # Isolated stale-lock fixture. It never serves a request.
        ws = WORK / "stale"
        cli("seed", CORE, ["init", "-w", ws, "--device", "cuda", "--arch", sm, "--mode", "copy",
                          "--with-runtime", "strix", "--with-runtime", "triton"])
        old = ws / "rsinfer.lock.toml"
        shutil.copyfile(old, E / "old.lock.toml")
        inherited = cli("inherited", CORE, ["resolve", *triple, "-w", ws], 1)
        negative(inherited, sm)
        positive(cli("renew", CORE, ["resolve", *triple, "-w", ws, "--reprobe"]))
        check(sha(old) == sha(E / "old.lock.toml"), "Resolve rewrote lock")
        negative(cli("forced", CORE, ["resolve", *triple, "-w", ws, "--reprobe", "--arch", "gfx90a"], 1), "gfx90a")
        new = cli("renew-install", CORE, ["install", *triple, "-w", ws, "--mode", "copy", "--reprobe"])
        fps.append(installed(new, ws, "renewed"))
    check(all(x == fps[0] for x in fps), "Package fingerprints differ")
    return fps[0]


def micro():
    engine = WORK / "ws-deploy/engine"
    sys.path.insert(0, str(engine))
    import torch
    from core.kernels.unit import KernelCatalog
    from kernels.qwen4.unit import Unit as Ref
    from kernels.qwen4_rocm.unit import Unit as Rocm
    cat = KernelCatalog(["cuda"])

    class Ctx:
        def use(self, name):
            check(name == "kernels.catalog@1", name)
            return cat

        def register(self, name, item, **kwargs):
            return self.use(name).register(item)

    ctx = Ctx()
    Ref(ctx, {})
    op = "qwen4.hc_norm@1"
    shape = {"bf16": 1, "hidden": 2048}
    check(cat.select(op, shape).fallback, "Expected reference before ROCm registration")
    Rocm(ctx, {})
    sel = cat.select(op, shape, "auto")
    check(not sel.fallback and sel.solution == "rocm." + op, "HC provider mismatch")
    fn = cat.resolve(sel.solution)
    check(fn.__module__ == "kernels.qwen4_rocm.ops" and fn.__name__ == "hc_norm"
          and Path(fn.__code__.co_filename).resolve().is_relative_to(engine), "Wrong kernel source")
    torch.manual_seed(495)
    x = torch.randn(8, 4, 2048, dtype=torch.bfloat16, device="cuda")
    w = torch.randn(8192, dtype=torch.bfloat16, device="cuda") * 0.1
    d = cat.definition(op)
    ref = cat.resolve(d.reference)(x, w, 1e-6)
    with cat.recording() as called:
        y = cat.call(op, shape, x, w, 1e-6)
    torch.cuda.synchronize()
    check(called == {sel.solution} and y.is_cuda and torch.isfinite(y).all().item(), "HC execution invalid")
    torch.testing.assert_close(y, ref, atol=d.tolerance.atol, rtol=d.tolerance.rtol)
    print(json.dumps(dict(solution=sel.solution, called=sorted(called), entry=cat.describe(sel.solution).entry,
                          fallback=sel.fallback, atol=d.tolerance.atol, rtol=d.tolerance.rtol,
                          max_abs=(y.float() - ref.float()).abs().max().item(), device=str(y.device))))


def plan_check(plan):
    g = plan["cuda_graph"]
    check(g["mode"] == "required" and g["buckets"] == [1, 2, 4, 8, 16] and g["reason"] == ""
          and all(g.get(k) is True for k in ("verify", "draft", "greedy_verify")), g)
    for phase in PHASES:
        table = plan[phase]["layers.qwen4@1"]
        for name in ("moe_fp8", "gdn_output_gate", "hc_norm", "linear", "paged_sparse_gqa", "ple_lookup",
                     "paged_index_score", "qsa_select", "qsa_expand"):
            key = "qwen4." + name + "@1"
            check(table.get(key) == "rocm." + key, (phase, key, table.get(key)))
        for name in ("ngram_hash", "ple_gate"):
            key = "qwen4." + name + "@1"
            check(table.get(key) == "reference." + key + " (fallback)", (phase, key, table.get(key)))
    check(plan["prefill"]["layers.qwen4@1"].get("qwen4.gdn_prefill@1") == "rocm.qwen4.gdn_prefill@1",
          "Expected prefill GDN")
    return {p: plan[p] for p in PHASES}


def events_check(log, windows):
    check("AMD495_MONITOR " in log, "Monitor missing in worker")
    events = [json.loads(line.removeprefix("AMD495_EVENT ")) for line in log.splitlines()
              if line.startswith("AMD495_EVENT ")]
    counts = {}
    for tag, (lo, hi) in windows.items():
        counts[tag] = ctr = dict(collections.Counter(x["op"] for x in events if x["tag"] == tag
                              and lo <= x["ns"] <= hi and x["device"].startswith("cuda")
                              and x["shape"] and all(n > 0 for n in x["shape"])))
        check(REQUIRED <= ctr.keys(), (tag, "Missing request hits", sorted(REQUIRED - ctr.keys())))
        check(ctr.get("VerifyGraphPlan.run", 0) + ctr.get("VerifyGraphPlan.run_dev", 0) > 0,
              (tag, "No verify replay"))
        if tag == "long":
            check(ctr.get("paged_index_score", 0) > 0, "Long request missed QSA indexer")
    return counts


def http(path, body=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request("http://127.0.0.1:18156" + path,
                                 data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with opener.open(req, timeout=300) as res:
        check(res.status == 200, res.status)
        return json.load(res)


def serve():
    marker = WORK / "active-request"
    worker = WORK / "run/host-a/snapshots/.run"
    # -P -s workers start from a snapshot. A system .pth exists only in this ephemeral container.
    site = Path(sysconfig.get_path("purelib")) / "rsinfer_495_trace.pth"
    with site.open("x") as f:
        f.write("import runpy; runpy.run_path('/kit/watch.py')\n")
    cmd = [sys.executable, "deploy/rsinfer.py", "serve", "/model",
           "--workspace", "/work/ws-deploy", "--run", "/work/run", "--device", "cuda",
           "--host", "127.0.0.1", "--port", "18156",
           "--max-context", "33792", "--max-rows", "16", "--max-slots", "88", "--token-budget", "2048",
           "--kv-dtype", "fp8", "--mem-fraction", "0.70", "--set", "state.kv.pages=14572", "--overlap",
           "--set", "model.qwen4_ple_host=true", "--set", "model.qwen4_prefill_kmajor=true",
           "--set", "model.qwen4_dense_w8_bytes=3221225472", "--set", "model.qwen4_decode_hc_w8=true",
           "--speculative-algorithm", "NEXTN", "--speculative-num-steps", "2", "--speculative-num-draft-tokens", "3",
           "--cuda-graph", "required", "--graph-buckets", "1", "2", "4", "8", "16",
           "--graph-memory-bytes", "2147483648", "--set", 'frontend.chat_template_kwargs={"enable_thinking":false}']
    save("serve-argv.json", cmd)
    log = E / "server.log"
    with log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=AMD, stdout=f, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 1200
        while "Engine ready! Serving " + MODEL not in log.read_text(errors="replace"):
            check(p.poll() is None and time.monotonic() < deadline, "Server not ready. Inspect server.log")
            time.sleep(2)
        logs = list(worker.glob("worker-*/log"))
        check(len(logs) == 1, f"Expected one fresh TP1 worker: {logs}")
        check(save("health.json", http("/health"))["status"] == "ok", "Unhealthy engine")
        models = save("models.json", http("/v1/models"))
        check(MODEL in [x["id"] for x in models["data"]], models)
        prompts = {
            "short": "Continue the sequence with the next twenty integers: 1, 2, 3, 4, 5,",
            "long": "Remember the number 495.\n" + " blue" * 3072 + "\nThe number to remember is",
        }
        windows, outputs = {}, {}
        for tag, prompt in prompts.items():
            request = save(tag + ".request.json", dict(model=MODEL, prompt=prompt, temperature=0,
                                 seed=495, ignore_eos=True, max_tokens=16, stream=False))
            start = time.monotonic_ns()
            marker.write_text(tag)
            try:
                result = save(tag + ".response.json", http("/v1/completions", request))
            finally:
                marker.unlink(missing_ok=True)
            windows[tag] = [start, time.monotonic_ns()]
            save("windows.json", windows)
            choice = result["choices"][0]
            check(result["model"] == MODEL and choice["text"].strip() and choice["finish_reason"] == "length"
                  and result["usage"]["completion_tokens"] == 16, f"Bad response {tag}")
            if tag == "long":
                check(2048 < result["usage"]["prompt_tokens"] <= 32768, "Long prompt outside test range")
            outputs[tag] = [choice["text"], choice["finish_reason"], result["usage"]]
        check(p.poll() is None, "Server exited early")
        raw = logs[0].read_text(errors="replace")
        plans = [json.loads(l[len("core.plan: "):]) for l in raw.splitlines() if l.startswith("core.plan: ")]
        check(plans, "Worker plan missing")
        tables = plan_check(save("plan.json", plans[-1]))
        counts = save("hits.json", events_check(raw, windows))
        return dict(tables=tables, counts=counts, outputs=outputs)
    finally:
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=80)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
        site.unlink(missing_ok=True)
        for path in [WORK / "run/engine.log", *worker.glob("worker-*/log")]:
            if path.exists():
                shutil.copyfile(path, E / ("engine.log" if path.name == "engine.log" else path.parent.name + ".log"))


def arm_main(arm):
    E.mkdir(parents=True, exist_ok=False)
    check(arm in ("A", "B", "C", "D"), "Invalid arm")
    check(hasattr(sys, "monitoring"), "Need CPython 3.12+ with sys.monitoring")
    check(not os.environ.get("HSA_OVERRIDE_GFX_VERSION"), "Remove HSA_OVERRIDE_GFX_VERSION")
    a = run("core-probe", [sys.executable, __file__, "probe"], CORE)
    b = run("deploy-probe", [sys.executable, __file__, "probe"], AMD)
    check(a == b and a["device"] == "cuda" and not a["cuda_version"], (a, b))
    sm = "sm%d%d" % tuple(a["capability"])
    check(a["arch"] == (sm if arm in ("A", "B") else "gfx1151"), a)
    packages = package_arm(arm, sm)
    data = dict(arm=arm, raw=a, packages=packages)
    if arm != "B":
        data["micro"] = run("hc", [sys.executable, __file__, "micro"], WORK)
        data.update(serve())
    save("result.json", data)
    print("Arm", arm, "completed", flush=True)


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "probe":
        probe()
    elif arg == "micro":
        micro()
    else:
        arm_main(arg)
