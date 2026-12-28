"""Re-read recorded checks. No write access to GitHub is needed."""
from pathlib import Path
import json
import re
import sys
import tomllib

from case import (TGT, check, events_check, fingerprint, negative, plan_check, positive, sha)

out = Path(sys.argv[1]).resolve()
base, fix, amd, reg, image = (out / "pins").read_text().splitlines()
check(re.fullmatch(r"sha256:[0-9a-f]{64}", (out / "image-id").read_text().strip()), "Missing Docker image ID")
check(len(json.loads((out / "weights.json").read_text())["shards"]) == 33, "Model metadata missing")
check(len({(out / a / "container-id").read_text() for a in "ABCD"}) == 4, "Reused container")
results, summary = {}, {}
common = None
for arm in "ABCD":
    root = out / arm

    def read(k):
        return json.loads((root / (k + ".json")).read_text())

    check((root / "exit").read_text().strip() == "0", f"Container {arm} failed")
    r = results[arm] = read("result")
    hw = r["raw"]
    check(r["arm"] == arm and hw == read("core-probe") == read("deploy-probe"), arm)
    check(hw["env_sha256"] == sha(out / ("base" if arm in "AB" else "fix") / "deploy/pkg/env.py"), "Probe changed")
    check(hw["device"] == "cuda" and hw["gcnArchName"].split(":")[0] == "gfx1151" and hw["hip"]
          and hw["cuda_version"] == "" and {"strix","triton"} <= set(hw["runtimes"]), hw)
    config = {k: v for k, v in hw.items() if k not in ("arch", "env_sha256")}
    if common is None:
        common = config
    check(common == config, "Hardware or runtime changed")
    sm = "sm%d%d" % tuple(hw["capability"])
    check(hw["arch"] == (sm if arm in "AB" else "gfx1151"), hw)
    cmds = {x["name"]: x for x in map(json.loads, (root / "commands.jsonl").read_text().splitlines())}
    for name in ("required", "recommend", "core", "deploy"):
        row = cmds[name]
        check(row["rc"] == int(arm == "B" and name != "recommend"), row)
        argv = row["argv"]
        check(("--arch" in argv) == (arm in "AD"), row)
        if arm in "AD":
            check(argv[argv.index("--arch")+1] == "gfx1151", row)
        if arm == "A":
            continue
        a_cmd = next(x["argv"] for x in map(json.loads, (out / "A/commands.jsonl").read_text().splitlines())
                     if x["name"] == name)
        if arm in "BC":
            i = a_cmd.index("--arch")
            del a_cmd[i:i+2]
        check(argv == a_cmd, "Arguments drifted: " + name)
    rec = read("recommend")
    summary[arm] = dict(raw=hw["arch"], target=rec["profile"], recommended=len(rec["packages"]),
                        install_rc=cmds["deploy"]["rc"])
    if arm == "B":
        negative(rec, sm, True)
        for key in ("required", "core", "deploy"):
            negative(read(key), sm)
        check(not r["packages"] and not list(root.glob("*.lock.toml")), "Unexpected B installation")
        continue
    positive(rec)
    positive(read("required"))
    pairs = [("core","core"), ("deploy","deploy")]
    if arm == "C":
        negative(read("inherited"), sm)
        negative(read("forced"), "gfx90a")
        positive(read("renew"))
        pairs += [("recommended-install","recommended"), ("renew-install","renewed")]
    for key, lockname in pairs:
        data = read(key)
        positive(data["resolve"])
        check(data["ok"] and data["verify"]["ok"] and
              {"gate0.layout","gate1.check_tree"} <= {g["gate"] for g in data["verify"]["gates"] if g["ok"]}, key)
        lock = tomllib.loads((root / (lockname + ".lock.toml")).read_text())
        pt = lock["profile"]
        check((pt["device"], pt["arch"], pt["cuda_version"]) == ("cuda","gfx1151",""), pt)
        check(fingerprint(lock["packages"]) == r["packages"] == fingerprint(data["lock"]["packages"]), key)
    check(r["packages"] == results["A"]["packages"], "Package fingerprint changed")
    hc = read("hc")
    check(hc == r["micro"] and hc["solution"] == "rocm.qwen4.hc_norm@1" and hc["called"] == [hc["solution"]]
          and hc["fallback"] is False and hc["device"].startswith("cuda"), hc)
    check(hc["entry"] == results["A"]["micro"]["entry"], "HC provider changed")
    files = list(root.glob("worker-*.log"))
    check(len(files) == 1, "Expected a single worker log")
    raw = files[0].read_text(errors="replace")
    plans = [json.loads(l.removeprefix("core.plan: ")) for l in raw.splitlines() if l.startswith("core.plan: ")]
    check(plans[-1] == read("plan"), "Plan/log mismatch")
    check(plan_check(plans[-1]) == r["tables"] == results["A"]["tables"], "Solution tables differ")
    check(read("serve-argv") == json.loads((out / "A/serve-argv.json").read_text()), "Server arguments changed")
    windows = read("windows")
    check(set(windows) == {"short", "long"}, "Missing request")
    check(events_check(raw, windows) == read("hits") == r["counts"], "Event log mismatch")
    for tag in ("short", "long"):
        check(read(tag+".request") == json.loads((out / ("A/" + tag + ".request.json")).read_text()), "Prompt drift")
        response = read(tag+".response")
        choice = response["choices"][0]
        check([choice["text"], choice["finish_reason"], response["usage"]] ==
              r["outputs"][tag] == results["A"]["outputs"][tag], f"Output drift in {arm}: {tag}")
    summary[arm].update(counts=r["counts"], hc_max_abs=hc["max_abs"],
                        usage={k:v[2] for k,v in r["outputs"].items()})
check(common is not None, "Missing hardware")
(out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
pr = f"""## Problem

On a HIP build the package probe turned the CUDA-compatible capability tuple into an NVIDIA SM identifier. On the tested AMD 495, the old unqualified target was `cuda/{sm}`. The recommended ROCm package could disappear even when resolving the model succeeded.

## Change

Keep the `cuda` device key. On HIP, read device 0's `gcnArchName`, remove feature suffixes, normalize valid gfx targets, and leave unknown values unspecified. Preserve CPU, NVIDIA, explicit overrides and existing lock inheritance. Users with a stale lock can refresh the profile with `--reprobe` during install.

## Hardware verification

Core `{base[:12]}` → `{fix[:12]}`. Device `gfx1151`, PyTorch `{common['torch']}`, HIP `{common['hip']}`. The same Qwen4 manifests and registry `{reg[:12]}` were used for every arm.

| Core / target | qwen4 recommendation | Required three-package install |
|---|---|---|
| Before / explicit gfx1151 | 10 including ROCm | passed |
| Before / automatic | 9, ROCm skipped | rejected for architecture |
| After / automatic | 10 including ROCm | passed |
| After / explicit gfx1151 | 10 including ROCm | passed |

All positive arms matched on package names, versions, units and digests. The new auto-only install also succeeded without device or runtime overrides. Checked stale-lock inheritance, re-probing, and an incompatible explicit override.

For serving, the separate AMD deployment fixture `{amd[:12]}` used its original probe or just the candidate `deploy/pkg/env.py`. On the three positive arms, the HC kernel passed its BF16 reference check. The prefill, decode and graph solution maps agreed. Observed nonempty ROCm MoE, GDN, HC, PLE and paged attention returns during fresh requests, long-input index scoring and successful verify graph replay. Both deterministic smoke responses matched across arms. This is a dispatch check, with no performance claim.

## Regression tests

The package suite is part of the non-framework CI selection. Counts overlap.
"""
(out / "pr-base.md").write_text(pr)
print("GPU evidence passed. CPU checks and publication are separate.")
print(json.dumps(summary, indent=2))
