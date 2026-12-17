#!/usr/bin/env python3
"""Direct hipcc builder for _rdna4_ops PyTorch C++/HIP extension (gfx1200/gfx1201)."""
import os
import subprocess
import sys
import sysconfig
import torch
from torch.utils.cpp_extension import include_paths, library_paths

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTENSIONS = {"_rdna4_ops": "rdna4_ops.hip", "_int8_ops": "int8_ops.hip"}


def default_out(name: str) -> str:
    return os.path.join(ROOT, "python", "rdna4_kernels", f"{name}{sysconfig.get_config_var('EXT_SUFFIX')}")


def detect_rdna4_arch() -> str:
    env_arch = os.environ.get("RDNA4_GPU_TARGET") or os.environ.get("PYTORCH_ROCM_ARCH")
    if env_arch:
        return env_arch
    try:
        if torch.cuda.is_available():
            gcn = getattr(torch.cuda.get_device_properties(0), "gcnArchName", "")
            arch = gcn.split(":")[0].strip()
            if arch.startswith("gfx12"):
                return arch
    except Exception:
        pass
    return "gfx1200"

ARCH = detect_rdna4_arch()

def build(out_path: str = None, name: str = "_rdna4_ops"):
    out_path = out_path or default_out(name)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    incs = [os.path.join(ROOT, "include"), sysconfig.get_path("include")] + include_paths()
    libs = library_paths()
    abi  = int(torch._C._GLIBCXX_USE_CXX11_ABI)

    arches = [a.strip() for a in ARCH.replace(";", ",").split(",") if a.strip()]
    cmd = [
        "hipcc", "-shared", "-fPIC", "-O3", "-std=c++20",
        *[f"--offload-arch={a}" for a in arches],
        "-D__HIP_PLATFORM_AMD__=1",
        "-DUSE_ROCM=1",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi}",
        f"-DTORCH_EXTENSION_NAME={name}",
        "-Rpass-analysis=kernel-resource-usage",
    ]
    for p in incs:
        cmd.append(f"-I{p}")
    cmd.append(os.path.join(ROOT, "csrc", EXTENSIONS[name]))
    for p in libs:
        cmd.append(f"-L{p}")
        cmd.append(f"-Wl,-rpath,{p}")
    cmd += ["-lc10", "-lc10_hip", "-ltorch", "-ltorch_cpu", "-ltorch_hip", "-ltorch_python", "-o", out_path]

    print(f"Building {out_path} for {','.join(arches)} (CXX11_ABI={abi})...")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        sys.exit(r.returncode)

    spills = []
    fn = None
    total = 0
    for line in (r.stderr + r.stdout).splitlines():
        if "Function Name:" in line:
            fn = line.split("Function Name:")[-1].strip()
        elif "ScratchSize [bytes/lane]:" in line:
            total += 1
            sz = int(line.split("ScratchSize [bytes/lane]:")[-1].strip().split()[0])
            if sz > 0:
                spills.append((fn, sz))
    print(f"Built {out_path}: {total} HIP kernels compiled, {len(spills)} VGPR spills!")
    if spills:
        for f, s in spills:
            print(f"  WARNING SPILL: {f} -> {s} B/lane")
    return out_path

if __name__ == "__main__":
    for ext in sys.argv[1:] or EXTENSIONS:
        build(name=ext)
