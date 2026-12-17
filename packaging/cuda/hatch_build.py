"""Compile kernels/cuda from the enclosing checkout and bundle libvelta_cuda.so.

Set VELTA_CUDA_ARCHS to a comma-separated list of SM versions
(default 80,86,87,89,90). A forward-compatible PTX image for the highest target
is appended automatically unless VELTA_CUDA_PTX=0.
"""

import os
import shutil
import subprocess
import sysconfig
from pathlib import Path
from tempfile import mkdtemp

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class CudaBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if self.target_name != "wheel":
            return
        checkout = Path(self.root).resolve().parents[1]
        if not (checkout / "kernels" / "cuda" / "Makefile").is_file():
            raise RuntimeError(
                f"Build velta-cuda inside a Velta checkout, not {checkout}"
            )
        # Build outside the source tree so the checkout stays clean.
        self.tmp = Path(mkdtemp(prefix="velta-cuda-"))
        skip = shutil.ignore_patterns(
            "*.o", "*.so", "*.so.*", "*.dylib", "velta-run*", "test_runtime*"
        )
        for name in ("runtime", "kernels/cuda"):
            shutil.copytree(checkout / name, self.tmp / name, ignore=skip)
        archs = (
            os.getenv("VELTA_CUDA_ARCHS", "80,86,87,89,90").replace(",", " ").split()
        )
        if not archs:
            raise RuntimeError("VELTA_CUDA_ARCHS must list at least one SM target")
        gencode_flags = [f"-gencode arch=compute_{a},code=sm_{a}" for a in archs]
        ptx = os.getenv("VELTA_CUDA_PTX", "").strip()
        if ptx != "0":
            ptx_arch = ptx or max(archs, key=lambda a: int(a))
            gencode_flags.append(
                f"-gencode arch=compute_{ptx_arch},code=compute_{ptx_arch}"
            )
        gencode = " ".join(gencode_flags)
        cuda = self.tmp / "kernels" / "cuda"
        make = ["make", "-j3", "-C", str(cuda), f"ARCH={gencode}", "LINEINFO="]
        result = subprocess.run(make, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(f"Cannot build the CUDA plugin:\n{result.stderr}")
        library = cuda / "libvelta_cuda.so"
        subprocess.run(["strip", "--strip-unneeded", str(library)], check=False)
        build_data["force_include"][str(library)] = "velta_cuda/libvelta_cuda.so"
        # The library is loaded through ctypes, so any Python 3 can use it.
        platform = os.getenv("VELTA_WHEEL_PLATFORM") or sysconfig.get_platform()
        platform = platform.replace("-", "_").replace(".", "_")
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{platform}"

    def finalize(self, version, build_data, artifact_path):
        if hasattr(self, "tmp"):
            shutil.rmtree(self.tmp, ignore_errors=True)
