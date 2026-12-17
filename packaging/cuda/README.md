# velta-cuda

Optional NVIDIA CUDA plugin for Velta. This package builds `libvelta_cuda.so` from `kernels/cuda/` into a standalone Linux wheel so an installed `velta` can run `.velta` files with `device="cuda"`.

```sh
pip install velta-*.whl velta_cuda-*.whl
velta doctor
velta bench model.velta --device cuda --mode fast
```

`velta` discovers `libvelta_cuda.so` automatically from the installed `velta_cuda` package before creating the first CUDA context. Setting `VELTA_CUDA_LIB` overrides automatic discovery. Because the plugin and `libvelta` share an internal ABI checked by header hash, install matching versions of `velta` and `velta-cuda`.

## Building from source

Neither package is on PyPI yet. Build both wheels from the same Velta checkout with the CUDA toolkit (`nvcc`) and `make` installed (builds run in a temporary directory outside the checkout):

```sh
uv build --wheel                                  # velta
uv build --wheel packaging/cuda                   # velta-cuda (sm_80..90 + PTX)
VELTA_CUDA_ARCHS=86 uv build --wheel packaging/cuda
```

`VELTA_CUDA_ARCHS` takes a comma-separated list of SM targets (default `80,86,87,89,90`, plus a forward-compatible PTX image for the highest target unless `VELTA_CUDA_PTX=0`). Wheel builds drop `-lineinfo`, strip symbols, and link the CUDA runtime statically so target machines need only an NVIDIA driver. Linux only; verified on RTX 3090.
