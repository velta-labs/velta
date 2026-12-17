"""Bundle libvelta and velta-run in platform wheels.

Set VELTA_BUILD_NATIVE=0 for a pure-Python wheel. Installed wheels never run a
compiler. Editable installs use `make -C runtime`.
"""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path
from tempfile import mkdtemp

from hatchling.builders.hooks.plugin.interface import BuildHookInterface


class NativeBuildHook(BuildHookInterface):
    def initialize(self, version, build_data):
        if (
            self.target_name != "wheel"
            or version == "editable"
            or os.getenv("VELTA_BUILD_NATIVE") == "0"
        ):
            return
        # Build outside the source tree so the checkout stays clean.
        self.tmp = Path(mkdtemp(prefix="velta-native-"))
        skip = shutil.ignore_patterns(
            "*.o", "*.so", "*.so.*", "*.dylib", "velta-run*", "test_runtime*"
        )
        for name in ("runtime", "kernels"):
            if (Path(self.root) / name).is_dir():
                shutil.copytree(Path(self.root) / name, self.tmp / name, ignore=skip)
        runtime = self.tmp / "runtime"
        darwin = sys.platform == "darwin"
        env = os.environ.copy()
        macos_target = None
        if darwin:
            macos_target = env.setdefault("MACOSX_DEPLOYMENT_TARGET", "15.0")
        library = "libvelta.1.dylib" if darwin else "libvelta.so.1"
        cflags = "CFLAGS=-O3" if darwin else "CFLAGS=-O3 -s"
        targets = [library, "velta-run-shared"]
        portable = darwin and os.getenv("VELTA_PORTABLE_WHEEL") == "1"
        # Compilers without OpenMP run serially. Portable macOS wheels always do.
        attempts = (["OPENMP="],) if portable else ([], ["OPENMP="])
        for flags in attempts:
            make = ["make", "-C", str(runtime), cflags, *flags, *targets]
            result = subprocess.run(make, env=env, capture_output=True, text=True)
            if result.returncode == 0:
                break
        else:
            raise RuntimeError(f"Cannot build the native runtime:\n{result.stderr}")
        build_data["force_include"].update(
            {
                str(runtime / library): f"velta/_lib/{library}",
                str(runtime / "velta-run-shared"): "velta/_lib/velta-run",
            }
        )
        metal = self.tmp / "kernels" / "metal"
        metal_opt = os.getenv("VELTA_BUILD_METAL")
        if darwin and metal_opt != "0" and (metal / "Makefile").is_file():
            result = subprocess.run(
                ["make", "-C", str(metal)], env=env, capture_output=True, text=True
            )
            if result.returncode == 0:
                plugin = metal / "libvelta_metal.dylib"
                build_data["force_include"][str(plugin)] = f"velta/_lib/{plugin.name}"
            elif portable or metal_opt == "1":
                raise RuntimeError(
                    f"Cannot build the Metal plugin:\n{result.stderr or result.stdout}"
                )
        # The library is called through ctypes, so any Python 3 can load it.
        if darwin:
            platform = f"macosx_{macos_target.replace('.', '_')}_{os.uname().machine}"
        else:
            platform = sysconfig.get_platform().replace("-", "_").replace(".", "_")
        build_data["pure_python"] = False
        build_data["tag"] = f"py3-none-{platform}"

    def finalize(self, version, build_data, artifact_path):
        if hasattr(self, "tmp"):
            shutil.rmtree(self.tmp, ignore_errors=True)
