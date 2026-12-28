"""Read-only RSInfer Qwen4 resolver check. Use trusted local checkouts and Python 3.12+.

Example:
python rsinfer_rocm_probe.py --core ./RSInfer --amd ./RSInfer-amd --packages ./rsinfer-packages
Add --live to use installed PyTorch, strix and Triton on an AMD gfx1151 machine.
No model, GPU kernels or inference services are started. No registry is contacted.
"""
import argparse
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["core", "amd", "packages"]:
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--live", action="store_true",
                        help="Probe the real gfx1151 host and importable runtimes. Default is a CPU simulation.")
    args = parser.parse_args()
    roots = [args.amd.resolve() / "deploy/packages", args.packages.resolve() / "packages"]
    if not (args.core / "deploy/pkg/env.py").is_file() or not all(p.is_dir() for p in roots):
        parser.error("Expected three repository roots. Check --core, --amd and --packages.")
    sys.path.insert(0, str(args.core.resolve()))
    from deploy.pkg.env import probe_environment
    from deploy.pkg.manifest import discover_variants
    from deploy.pkg.resolver import resolve_packages

    registry = discover_variants(roots)
    rocm = "kernels-qwen4-rocm"
    wanted = ["qwen4", "kernels-qwen4", rocm]
    for name in wanted:
        if name not in registry:
            parser.error("Missing package " + name + " in --amd or --packages")
    if args.live:
        try:
            import torch
        except (ImportError, OSError) as exc:
            parser.error(f"--live needs a working ROCm PyTorch installation ({exc})")
        if not getattr(torch.version, "hip", None) or not torch.cuda.is_available():
            parser.error("--live needs a visible ROCm device")
        arch = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", ""))
        if arch.split(":", 1)[0].lower() != "gfx1151":
            parser.error("This comparison targets gfx1151. Actual gcnArchName=" + repr(arch))
        mode = "live"
        context = nullcontext()
        options = {"extra_runtimes_to_probe": ("strix", "triton")}
    else:
        arch = "gfx1151:sramecc-:xnack-"
        fake = SimpleNamespace(
            version=SimpleNamespace(hip="7.0", cuda=None),
            cuda=SimpleNamespace(is_available=lambda: True, get_device_capability=lambda i: (11, 5),
                                 get_device_properties=lambda i: SimpleNamespace(gcnArchName=arch)),
        )
        mode = "simulated"
        context = patch.dict(sys.modules, {"torch": fake})
        options = {"detect_runtimes": False, "with_runtimes": ("strix", "triton")}

    results = []
    with context:
        for label, overrides in [("auto", {}), ("explicit", {"device": "cuda", "arch": "gfx1151"})]:
            target = probe_environment(**options, **overrides)
            for request in [wanted[:1], wanted]:
                result = resolve_packages(request, registry, target)
                packages = [pkg.name for pkg in result.packages]
                results.append(dict(selection=label, request=request, profile=target.summary(),
                                    resolved=result.ok, package_count=len(packages),
                                    rocm_selected=result.ok and rocm in packages,
                                    skipped={s.package: list(s.reasons) for s in result.skipped_recommends},
                                    errors=list(result.errors)))
    print(json.dumps(dict(mode=mode, gcnArchName=arch, results=results), ensure_ascii=False, indent=2))
    if not all(r["rocm_selected"] for r in results[2:]):
        return 2
    return 0 if all(r["rocm_selected"] for r in results[:2]) else 1


if __name__ == "__main__":
    sys.exit(main())
