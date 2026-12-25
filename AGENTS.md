# cpp-tiff: instructions for coding agents

> **Keep this file current.** It describes the branch or tag you are reading it on. A change that alters
> anything stated here (an install step, a command or option, an environment variable, a supported system or
> version, a build, test or release step) updates this file in the same commit, and
> `python3 .github/scripts/check_agents_md.py` must pass. It finds names that are gone, not new ones: add new
> arguments, variables and options by hand. If something here is wrong, fix it; do not work around it.
>
> Checked against release `1.9.1`.

## What this is

A parallel TIFF reader and writer on libtiff and OpenMP: strips or tiles, LZW, zstd, deflate or none, grayscale
and RGB/RGBA; reads into and writes from GPU memory on Linux. Python and MATLAB bindings.

- Ships: the PyPI package `cpp-tiff` (import `cpptiff`); the C++ library `libcppTiff` with its headers; the MATLAB
  MEX functions `parallelReadTiff`, `parallelWriteTiff`, `getImageSizeMex` (release archives), and
  `parallelReadTiffGPU`, `parallelWriteTiffGPU` (built from source only).
- Runs on: Python 3.9 to 3.15; Linux x86-64 (glibc 2.26 or newer), macOS 13 or newer on Apple silicon, Windows 10
  or newer. Needs: nothing; MATLAB for the MEX files; a GPU is optional.
- Status: maintained. License: BSD-3-Clause (`LICENSE`; bundled code: `THIRD_PARTY_NOTICES.md`, `licenses/`). Used by `petakit5d`.

## Use it

### Install and check

```sh
python -m pip install -U pip                # an older pip (before 20.3) silently takes cpp-tiff 1.1.3
python -m pip install "cpp-tiff>=1.9"       # wheels only
python -m pip install "cpp-tiff[gpu]>=1.9"  # adds nvCOMP; gpu=True also needs CuPy: pip install cupy-cuda12x
python -c "import importlib.metadata as m, cpptiff; print(m.version('cpp-tiff'))"   # 1.9.1
python -c "import numpy as np, cpptiff; cpptiff.write_tiff('t.tif', np.ones((3, 4, 5), np.uint16)); print(cpptiff.read_tiff('t.tif').shape)"
```

MATLAB: unpack a GitHub release's archive and `addpath` the folder (`README.md`, "MATLAB"). C++: "Build" below.

### Main entry points
#### Python
```python
import numpy as np
import cpptiff

im = np.zeros((10, 64, 32), np.uint16)                      # (z, y, x), C order
cpptiff.write_tiff("a.tif", im, "zstd", num_threads=4)      # 'lzw' (default), 'zstd', 'none'; tile=<multiple of 16>
a = cpptiff.read_tiff("a.tif", [2, 5])                      # slices 2, 3, 4: 0-based, end excluded
f = cpptiff.read_tiff("a.tif", order="F")                   # MATLAB's (y, x, z), F-contiguous
```

- Color: (z, y, x, c), with `order="F"` (y, x, c, z); a single (y, x, c) image needs `rgb=True`. `out=` reads into an
  existing NumPy or GPU array. Also `read_tiff_batch`, `get_image_shape`, `gpu_available`, `gpu_nvcomp_version`,
  `gpu_release_buffers`, `GpuError`: docstrings in `python/cpptiff/cpptiffwrappers.py`.

#### MATLAB
```matlab
parallelWriteTiff('a.tif', im, 'w', 'zstd');   % mode 'w' | 'wc' (classic) | 'a'; 'lzw' | 'zstd' | 'none'; tile
im = parallelReadTiff('a.tif', [1 10]);        % (y, x, z), color (y, x, c, z); slices 1 to 10, 1-based, inclusive
sz = getImageSizeMex('a.tif');                 % [y x z], color [y x z c]
```

#### C++
Headers `parallelreadtiff.h`, `parallelwritetiff.h`, `helperfunctions.h`, `gpureadtiff.h`, `gpuwritetiff.h` (in
`src/`, installed under the prefix's `include`); link `-lcppTiff`. Writers return 0 on success; `getTiffInfo`
returns 2 for a file that is cut short (`info.z` slices can be read); `free` what readers return; GPU calls can be
lent GPU memory (`GpuTiffScratch`). Modes "w", "wc", "wf", "a": `README.md`. `~` in names: `expandTilde` first.

```cpp
#include <cstdlib>
#include <vector>
#include "helperfunctions.h"
#include "parallelreadtiff.h"
#include "parallelwritetiff.h"
int main(){
    std::vector<uint16_t> a(5 * 64 * 32, 7);  // (z, y, x) row-major
    // x, y, z, name, data, bits, startSlice, stripSize (0: chosen), mode, transpose, compression, sampleFormat (1: uint)
    if(writeTiffParallelWrapper(32, 64, 5, "a.tif", a.data(), 16, 0, 0, "w", false, "lzw", 1)) return 1;
    uint64_t* dims = getImageSize("a.tif");   // {y, x, z}
    void* b = readTiffParallelWrapperNoXYFlip("a.tif");  // (z, y, x); readTiffParallelWrapper: MATLAB's (y, x, z)
    free(b); free(dims);
}
```

### Environment variables and settings

| Name | Effect |
|---|---|
| `OMP_NUM_THREADS` | default threads per call; else every CPU (see "Threads and memory") |
| `CPPTIFF_NVCOMP_LIBRARY` | path of a libnvcomp file to load (else the `gpu` extra's package is found) |
| `CPPTIFF_NVCOMP` | `0`: never load nvCOMP; the CPU does zstd and deflate |
| `CPPTIFF_GPU_STRICT` | `1`: GPU calls fail where the CPU would do zstd/deflate, or a read, for want of nvCOMP or GPU memory |
| `CPPTIFF_GPU_TIMEOUT` | seconds a GPU call waits for each part's GPU work, and for other calls (default 30 + 1 per 50 MB; `0`: no limit, but the default for some waits for other calls: `docs/gpu-memory.md`) |
| `CPPTIFF_GPU_PART_MAX_MB`, `CPPTIFF_GPU_WRITE_PART_MB` | most a GPU read or write sends at once (default: by the GPU; less when GPU memory is short) |
| `CPPTIFF_GPU_KEEP_MB` | most pinned staging a host-decoding GPU read keeps (default min(1024, memory/8); 0: none): `docs/gpu-memory.md` |
| `CPPTIFF_GPU_LZW` | `0`: decode LZW on the CPU in GPU reads |
| `CPPTIFF_GPU_PROFILE` | any value but `0`: print where each GPU call's time went (stderr) |
| `CPPTIFF_GPU_LEND` | unset: a Python read short of GPU memory borrows what PyTorch/CuPy hold idle where that is expected to be faster; `1`: all GPU calls borrow it, and PyTorch's/CuPy's own allocations can then fail; `0`: none |
| `CPPTIFF_GPU_ROOM` | MiB of room for zstd parts (`0`: none) |
| `CPPTIFF_FORK_DIRECT` | `0`: in a forked child, 1-thread reads also go to the child's helper thread |

Tests only: `CPPTIFF_GPU_TEST_FAIL`, `CPPTIFF_GPU_TEST_NO_CPU`, `CPPTIFF_GPU_WRITE_HOST`, `CPPTIFF_COPY_DIRECTORIES`,
`CPPTIFF_LINK_SLICES`, `CPPTIFF_TEST_NVCOMP_VERSION`. More: `README.md`, `docs/gpu-memory.md`, `src/gpu*tiff.h`.

### GPU

- Optional, for Python, C++ and MATLAB's `*GPU` functions. Needs Linux, an NVIDIA GPU of compute capability 7.0
  (Volta) or newer and its driver, no CUDA toolkit (the driver and nvCOMP are loaded at run time). nvCOMP 5 or 6
  (`gpu` extra) does zstd and deflate on the GPU; without it the CPU does, and the first such call says so on
  stderr. CuPy for `gpu=True` (else `ImportError`).
- Check: `python -c "import cpptiff; print(cpptiff.gpu_available(), cpptiff.gpu_nvcomp_version())"`: `(True, '')`
  or `(False, why)`, then `(version, '')` or `(None, why)`.
- The device: that of the memory given (`out=`, the data), or CuPy's current one (`gpu=True`). GPU failures,
  a missing GPU too, raise `GpuError` ("GPU: ..."; MATLAB `tiff:gpuError`); a CPU read of the file still works.
- A child forked after its parent used CUDA (`gpu_available()` too) cannot use the GPU: use spawn or forkserver.
- GPU calls run beside CUDA graph captures in any thread; on a stream being captured they raise `GpuError`, queueing
  nothing: `README.md`, "GPU calls beside torch.cuda.graph".

### Threads and memory

- A call uses `num_threads` (Python), else `OMP_NUM_THREADS` (not MATLAB on Linux: `maxNumCompThreads`), else every CPU.
- Python calls release the GIL, so threads can call at once. Forked children (multiprocessing, DataLoader)
  work: import `cpptiff` before forking; give each thread or worker its share of CPUs (`num_threads`).
- GPU calls keep GPU and pinned buffers (GBs after big zstd calls), which `gpu_release_buffers()` frees, or borrow
  them (`CPPTIFF_GPU_LEND`). What they do when short of GPU memory: `README.md`, "GPU memory".

### Limits and pitfalls

- Python raises `FileNotFoundError` (missing file), `RuntimeError` (damaged, or a page it would read wrong: README
  "What it reads"), `CutShortError` (a `RuntimeError`, with `.slices`) for a file that is cut short, and `ValueError`/
  `TypeError`/`IndexError` (input); MATLAB errors carry identifiers such as `tiff:tiffError`.
- Windows: after a MEX file has run, `libcppTiff.dll` and GCC's runtime DLLs stay loaded until MATLAB exits.
- No wheels for Intel Macs, Linux on ARM or free-threaded Python on Windows (elsewhere: with the GIL).

## Work on it
### Layout

```text
src/            the library; src/gpu/: GPU code (CUDA driver API, kernels)
python/         setup.py, pyproject.toml (cibuildwheel), the module cpptiff.cpp, gilrelease.h, lender.h, threads_at_rest.h, steptimes.h, package, tests
mexSrc/         MEX sources and compile_<name>.m scripts for the release builds
tests/          C++ tests (CTest) and test_matlab.m; benchmarks/: -DBUILD_BENCH=ON, see benchmarks/README.md
```

`src/gpu/kernels_ptx.h` is generated from `src/gpu/kernels.cu` by `python3 src/gpu/gen_kernels_ptx.py` (CUDA 12's
NVRTC: `pip install nvidia-cuda-nvrtc-cu12`; no GPU). Regenerate it only when
`kernels.cu` changes: other NVRTC builds change lines. `python/LICENSE`, `python/THIRD_PARTY_NOTICES.md`, `python/licenses/` copy the root's.
Configuring downloads libtiff 4.7.1, zlib, libdeflate and zstd, pinned by hash,
and adds a fix to libtiff's `tif_zip.c` (`CMakeLists.txt`): check it when updating libtiff.

### Build

GCC with OpenMP (Linux; Homebrew `gcc@13` on macOS, as in CI: Apple Clang has no OpenMP) or MinGW-w64 (Windows;
CI: MSYS2 UCRT64). CMake 3.18+ (else `pip install cmake`).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DCMAKE_INSTALL_LIBDIR=lib   # ~70 s, downloads
cmake --build build --parallel 8                     # ~25 s on 8 cores, 0.4 GB memory, 60 MB of disk
cmake --install build --prefix install               # the library in install's lib, headers in its include
```

`pip install python/` from a clone fails on Linux (its CMake finds no CMakeLists.txt in `python/`). Build the module
like CI, without its path maps, against `install` (Linux; macOS, Windows: tests.yml):

```sh
python -m pip install numpy "pybind11>=3.1.0"
EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -O2 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) python/cpptiff.cpp -o python/cpptiff/cpptiff$EXT \
    -Iinstall/include -Linstall/lib -lcppTiff -Wl,-rpath,$PWD/install/lib -static-libstdc++ -Wl,--exclude-libs,ALL
```

MEX files: `.github/scripts/build_mex.m` (MATLAB line under "Test") builds all five into one folder (the GPU
ones: Linux, Parallel Computing Toolbox), linked to `install` by RPATH. The release scripts
`mexSrc/compile_<name>.m` need patchelf and an install of their own: `README.md`, "parallelReadTiffGPU".

### Test

```sh
ctest --test-dir build --output-on-failure              # C++: 26 to 42 min; -j 4, on Linux with no GPU and 16 GB: 18 to 30 (GPU tests with no GPU show "Skipped")
PYTHONPATH=python python python/tests/test_python.py    # Python: 3 to 4 min; ends "cpptiff Python tests PASSED"
matlab -batch "addpath('.github/scripts', 'tests'); build_mex(fullfile(pwd, 'install'), fullfile(pwd, 'mex')); test_matlab(fullfile(pwd, 'mex'))"
```

- CTest names: `roundtrip`, `growing`, `growing_map` (Linux), `forkunload` and `exitbeside` (not Windows), `nothrow`, `firstfork` and `rewritten` (Linux), `unload` (Windows), `gpuslots`, and the GPU group below.
- MATLAB (licensed; CI: R2024b): under a minute with the MEX build; ends "MATLAB tests PASSED".
- The C++ and Python tests use the first visible NVIDIA GPU, some also the second, and fill much of its memory.
  On a shared machine, or to skip them: `CUDA_VISIBLE_DEVICES=`.
- No linter or formatter. A change adds a test (`tests/` or `python/tests/test_python.py`) and updates `README.md`.
  Before a commit the C++ and Python tests pass, after `mexSrc/` changes MATLAB's, after library changes also
  `bash .github/scripts/check_exports.sh install/lib/libcppTiff.so` and
  `bash .github/scripts/check_build_paths.sh "$PWD" install/lib/libcppTiff.so "$PWD/build"`.

### Tests that CI does not run

CI has no GPU: these skip there. They need what "GPU" lists, nvCOMP for its cases. In a clone:

```sh
python -m pip install "nvidia-libnvcomp-cu12>=5,<7" "cupy-cuda12x[ctk]"   # [ctk]: CUDA libraries CuPy loads (CuPy 14: Python 3.10+)
export CPPTIFF_NVCOMP_LIBRARY=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/libnvcomp/lib64/libnvcomp.so.6
```

Without that variable the C++ tests and MATLAB try only `libnvcomp.so.6` and `.5` on the loader's path. Run a row's
Python script as `PYTHONPATH=python python <script>`, and again with `CPPTIFF_GPU_LEND=1`.

| Tests | Need | Run |
|---|---|---|
| C++ GPU: `gpu*`, `nvcomp_*` (no GPU: `gpuask`, `gpuidle`, `gpushort*`, `gpuorder`, `gpulist`, `gpuheld*`, `gpuparts*`, `gpustrips`, `gpukernels`, `gpucount`, `gpuchecks`, `gpuended`, `gpunever`, `gpulate*`, `gpuroom*`; `lenderform`, `steptimes`, `forecast*`) | the build above | `ctest --test-dir build --output-on-failure -R 'gpu|nvcomp|lender|steptimes|forecast'` |
| Python GPU part of the suite | CuPy; PyTorch for the lending checks, else skipped | the Python test line above |
| the question to PyTorch/CuPy (no GPU) | the build above | `python/tests/gpu_ask.py`, with `CPPTIFF_TEST_STANDINS=build/fakecuda` |
| GPU work set aside after timeouts (~8 min; with two GPUs, also that the other goes on) | CuPy with `[ctk]` (cuBLAS), PyTorch | `python/tests/gpu_lost_work.py <dir>` |
| the question for idle memory beside threads (no GPU, 8 min) | Linux, g++/`$CXX`, 4 CPUs | `python/tests/gpu_lender_tiff.py`; `threads_walk.py`. It, `gpu_lender.py`, `lender_library.cpp` are cpp-zarr's too |
| reads that borrow idle memory, on the real allocators (~10 min) | PyTorch; CuPy | `python/tests/gpu_idle.py real torch` (and `real cupy`) |
| pinned memory GPU reads keep | CuPy | `python/tests/gpu_pinned_trim.py <dir>` |
| GPU calls in forked children | CuPy | `python/tests/pyfork_gpu.py <dir> clean` (and `cudaparent`) |
| MATLAB GPU sections (11, 12 of test_matlab.m) | Parallel Computing Toolbox | the MATLAB line under "Test" |
| release archives: build paths, symbol versions, names shared with cpp-zarr | the archives; both libraries | in `.github/scripts/`: `check_release_paths.py <archive>`; `check_release_abi.py --max GLIBCXX_3.4.28 --max CXXABI_1.3.12 <archive>`; `check_shared_exports.sh <libcppTiff> <cpp-zarr's library>` |

Run the GPU rows before a release and after GPU code changes (`src/gpu*`, `*gpumex.cpp`, the wrappers' GPU parts).

### CI
- `.github/workflows/tests.yml`: every push (branches, tags), pull requests, by hand; 30 to 60 minutes. Jobs: license
  copies and this file's check; C++ and Python on ubuntu-24.04 (Python 3.11, 3.12, 3.15, 3.14t, 3.15t), macos-15 (3.12, 3.15),
  windows-2025 (build, build-path and export checks, both suites); C++ and the export check with the release's
  Windows GCC 12.2; MATLAB tests on the three systems. Every job gates; it builds no release.

### Conventions
- The library exports its own functions and libtiff's (`README.md`, "What the library exports"). Define a function it
  exports with `CPPTIFF_API` (`src/apiexport.h`) and name it in `own_api` in `.github/scripts/check_exports.sh`, which
  fails on anything else, as `check_build_paths.sh` does on build-machine paths.
- The Linux wheel image pinned in `python/pyproject.toml` changes only together with cpp-zarr's (one shared libgomp).
- A commit message is one sentence, past tense: what changed and why, with its measurements. Branches: `main`, `dev`.

### Releases
- The version is in `CMakeLists.txt` (`project(... VERSION ...)`) and `python/setup.py` (`version=`), and in this
  file: the "Checked against release" line, the install check's comment and the `cpp-tiff>=` floors.
- A release is a tag `vX.Y.Z`, a GitHub release with notes and the MATLAB archives, and wheels on PyPI; a build
  server makes both (cibuildwheel settings in `python/pyproject.toml`). Agents only prepare it.

## Never

- Never commit data files, credentials, or a site's host, path, user or dataset names.
- Never call libtiff directly from a MEX file: it binds to MATLAB's own (`mexSrc/getimagesizemex.cpp`).
- Never tag, publish or upload without a maintainer's go for that release; never force-push.
- Never add a `CLAUDE.md` or `AGENTS.override.md`: tools would read it instead of this file.

<!-- agents-md: template 1; modules: gpu compute -->
