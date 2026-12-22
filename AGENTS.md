# cpp-tiff: instructions for coding agents

> **Keep this file current.** It describes the branch or tag you are reading it on. A change that alters
> anything stated here (an install step, a command or option, an environment variable, a supported system or
> version, a build, test or release step) updates this file in the same commit, and
> `python3 .github/scripts/check_agents_md.py` must pass. If something here is wrong, fix it; do not work around it.
>
> Checked against release `1.9.1`.

## What this is

A parallel TIFF reader and writer built on libtiff and OpenMP: stacks of strips or tiles, LZW, zstd, deflate or
none, grayscale and RGB/RGBA; reads into and writes from GPU memory on Linux. Python and MATLAB bindings.

- Ships: the PyPI package `cpp-tiff` (import `cpptiff`); the C++ library `libcppTiff` with its headers; the MATLAB
  MEX functions `parallelReadTiff`, `parallelWriteTiff`, `getImageSizeMex` (release archives), and
  `parallelReadTiffGPU`, `parallelWriteTiffGPU` (built from source only).
- Runs on: Python 3.9 to 3.15; Linux x86-64 (glibc 2.26 or newer), macOS 13 or newer on Apple silicon, Windows 10
  or newer. Needs: nothing; MATLAB for the MEX files; a GPU is optional.
- Status: maintained. License: BSD-3-Clause (`LICENSE`; bundled code: `THIRD_PARTY_NOTICES.md`, `licenses/`).
  Docs: `README.md`. Used by `petakit5d`.

## Use it

### Install and check

```sh
python -m pip install -U pip                # an older pip (before 20.3) silently takes cpp-tiff 1.1.3
python -m pip install "cpp-tiff>=1.9"       # wheels only: Linux x86-64, macOS arm64, Windows x86-64
python -m pip install "cpp-tiff[gpu]>=1.9"  # adds nvCOMP; gpu=True also needs CuPy: pip install cupy-cuda12x
python -c "import importlib.metadata as m, cpptiff; print(m.version('cpp-tiff'))"   # 1.9.1
python -c "import numpy as np, cpptiff; cpptiff.write_tiff('t.tif', np.ones((3, 4, 5), np.uint16)); print(cpptiff.read_tiff('t.tif').shape)"
```

MATLAB: a GitHub release's archives (`linuxMatlab.tar.gz`, `macArmMatlab.tar.gz`, `windowsMatlab.zip`) hold the MEX
files and the library; unpack and `addpath` the folder. C++: build and install with CMake ("Build").
<!-- check-agents-md: ignore linuxMatlab.tar.gz macArmMatlab.tar.gz -->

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
`src/`, installed under the prefix's `include`); link `-lcppTiff`. Writers return 0 on success; `free` what readers return; GPU calls can be lent GPU memory (`GpuTiffScratch`).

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

- Directories go before the data, except on macOS ("wc": classic, "wf": first on macOS). `~` expands (not Windows).

### Environment variables and settings

| Name | Effect |
|---|---|
| `OMP_NUM_THREADS` | default threads per call (Python, C++, MATLAB on macOS and Windows); else every CPU |
| `CPPTIFF_NVCOMP_LIBRARY` | path of a libnvcomp file to load (else the `gpu` extra's package is found) |
| `CPPTIFF_NVCOMP` | `0`: never load nvCOMP; zstd and deflate are then done on the CPU |
| `CPPTIFF_GPU_STRICT` | `1`: GPU reads and writes fail instead of doing zstd/deflate on the CPU for want of nvCOMP or of GPU memory for nvCOMP (its start, a write's compressor) |
| `CPPTIFF_GPU_TIMEOUT` | seconds a GPU call waits for each part's GPU work, for other calls when short of GPU memory or as nvCOMP starts, and at its start while one is (default 30 + 1 per 50 MB; `0`: no limit, but the default at the start) |
| `CPPTIFF_GPU_PART_MAX_MB`, `CPPTIFF_GPU_WRITE_PART_MB` | most a GPU read or write sends at once (default sized to the GPU; smaller when GPU memory is short) |
| `CPPTIFF_GPU_KEEP_MB` | pinned staging a host-decoding GPU read keeps: each of 2 buffers up to half, a strip or tile bigger than a part up to all; 0: none (default min(1024, memory/8)) |
| `CPPTIFF_GPU_LZW` | `0`: decode LZW on the CPU in GPU reads |
| `CPPTIFF_GPU_PROFILE` | `1`: print where each GPU read's or write's time went (stderr) |
| `CPPTIFF_GPU_LEND` | `0`: no GPU call borrows from PyTorch or CuPy (read at the first GPU call) |
| `CPPTIFF_FORK_DIRECT` | `0`: in a forked child, 1-thread calls also go to the child's helper thread |

Tests only: `CPPTIFF_GPU_TEST_FAIL`, `CPPTIFF_GPU_TEST_NO_CPU`, `CPPTIFF_GPU_WRITE_HOST`, `CPPTIFF_COPY_DIRECTORIES`,
`CPPTIFF_LINK_SLICES`, `CPPTIFF_TEST_NVCOMP_VERSION`. Details: `README.md`, `src/gpureadtiff.h`, `src/gpuwritetiff.h`.

### GPU

- Optional, Linux only: reads into GPU memory and writes from it (Python, C++, MATLAB's `*GPU` functions).
- Needs an NVIDIA GPU of compute capability 7.0 (Volta) or newer and its driver; no CUDA toolkit to build or run
  (the driver and nvCOMP are loaded at run time). nvCOMP 5 or 6 (`gpu` extra) does zstd and deflate on the GPU;
  without it they run on the CPU and the first such call says so on stderr. CuPy for `gpu=True`.
- Check it: `python -c "import cpptiff; print(cpptiff.gpu_available(), cpptiff.gpu_nvcomp_version())"`: `(True, '')`
  or `(False, why)`, then `(version, '')` or `(None, why)`. Without a GPU, GPU calls raise `cpptiff.GpuError`.
- The device is that of the memory given (`out=`, the data), or CuPy's current device for `gpu=True`. GPU-path
  failures raise `cpptiff.GpuError` ("GPU: ..."; MATLAB `tiff:gpuError`); a CPU read of the file still works.
- A child forked after its parent used CUDA (`gpu_available()` too) cannot use the GPU: spawn or forkserver workers.
- GPU calls run beside CUDA graph captures (`torch.cuda.graph`) in any thread and leave them valid; one whose stream
  (by default the current stream of its memory's library) is being captured, or is the legacy default stream while a
  blocking stream is captured (CuPy's `Stream()`), raises `GpuError` before it queues anything: `README.md`.

### Threads and memory

- A call uses `num_threads` (Python), else `OMP_NUM_THREADS`, else every CPU. MATLAB on Linux uses
  `maxNumCompThreads` and ignores `OMP_NUM_THREADS`; on macOS and Windows it is the reverse.
- Python calls release the GIL and run at once from several threads. Forked children (multiprocessing, PyTorch
  DataLoader) work: import `cpptiff` before forking; give each thread or worker a share of the CPUs (`num_threads`).
- Python GPU calls borrow GPU buffers from PyTorch's or CuPy's allocator; other calls (and `CPPTIFF_GPU_LEND=0`) keep
  GPU and pinned buffers (GBs after big zstd calls), which `gpu_release_buffers()` frees. Short of GPU memory calls wait
  their turn, free idle buffers and use smaller parts before they raise `GpuError` ("... Not enough GPU memory ..."), up
  to their limit (reads: 30 s by default). Calls that allocate can wait seconds beside big GPU frees: `README.md`.

### Limits and pitfalls

- Python raises `FileNotFoundError` for a missing file, `RuntimeError` for a damaged one, `ValueError`/`TypeError`
  for bad arguments; MATLAB errors carry identifiers such as `tiff:tiffError`.
- Windows: after a MEX file has run, `libcppTiff.dll` and the GCC runtime DLLs stay loaded until MATLAB exits.
- No wheels for Intel Macs, Linux on ARM or free-threaded Python on Windows; no GPU calls on macOS and Windows.

## Work on it

### Layout

```text
src/            the library; src/gpu/: GPU code (CUDA driver API, kernels)
python/         setup.py, pyproject.toml (cibuildwheel), the pybind11 module cpptiff.cpp, package, tests
mexSrc/         MEX sources and compile_<name>.m scripts for the release builds
tests/          C++ tests (CTest) and test_matlab.m; benchmarks/: -DBUILD_BENCH=ON, see benchmarks/README.md
```

`src/gpu/kernels_ptx.h` is generated from `src/gpu/kernels.cu` by `python3 src/gpu/gen_kernels_ptx.py` (CUDA 12's
NVRTC: `pip install nvidia-cuda-nvrtc-cu12`; no GPU). Other NVRTC builds than the tracked file's (the CUDA 12.4
toolkit's) change lines of it: regenerate it only with a change to `kernels.cu`. `python/LICENSE`, `python/THIRD_PARTY_NOTICES.md`, `python/licenses/` copy the root's.
CMake downloads libtiff 4.7.1, zlib, libdeflate and zstd at configure time, pinned by hash; nothing is vendored.

### Build

GCC with OpenMP (Linux; Homebrew `gcc@13` on macOS, as CI uses: Apple Clang has no OpenMP) or MinGW-w64 (Windows,
MSYS2 UCRT64 in CI). CMake 3.18 or newer (else `pip install cmake`). The first configure needs the network.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=ON -DCMAKE_INSTALL_LIBDIR=lib   # ~70 s, downloads
cmake --build build --parallel 8                     # ~25 s on 8 cores, 0.4 GB memory, 60 MB of disk
cmake --install build --prefix install               # the library in install's lib, headers in its include
```

`pip install python/` from a clone fails on Linux (its setup.py runs CMake in `python/`, which has no
CMakeLists.txt). Build the module as CI does, against the `install` folder (Linux; macOS and Windows: tests.yml):

```sh
python -m pip install numpy pybind11
EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
g++ -O2 -std=c++17 -shared -fPIC $(python -m pybind11 --includes) python/cpptiff.cpp -o python/cpptiff/cpptiff$EXT \
    -Iinstall/include -Linstall/lib -lcppTiff -Wl,-rpath,$PWD/install/lib -static-libstdc++ -Wl,--exclude-libs,ALL
```

MEX files: `.github/scripts/build_mex.m` (the MATLAB line under "Test") builds all five into one folder (the GPU
ones on Linux with the Parallel Computing Toolbox), linked to the `install` folder by RPATH. The release scripts
`mexSrc/compile_<name>.m`, run from `mexSrc`, need an install in `../jenkinsBuild/install` with `lib64`
(`-DCMAKE_INSTALL_LIBDIR=lib64`) and patchelf, and write `../linux`: copy `libcppTiff.so` and `libstdc++.so.6.0.32` there.

### Test

```sh
ctest --test-dir build --output-on-failure              # C++: ~30 s on 8 cores (GPU tests pass as skipped)
PYTHONPATH=python python python/tests/test_python.py    # Python: seconds; ends "cpptiff Python tests PASSED"
matlab -batch "addpath('.github/scripts', 'tests'); build_mex(fullfile(pwd, 'install'), fullfile(pwd, 'mex')); test_matlab(fullfile(pwd, 'mex'))"
```

- CTest names: `roundtrip`, `forkunload` (not Windows), `unload` (Windows), `gpuslots`, and the GPU group below.
- MATLAB (a licence; CI uses R2024b): under a minute with the MEX build; ends "MATLAB tests PASSED".
- No linter or formatter. Before a commit: the C++ and Python tests pass, and the MATLAB tests for changes under `mexSrc/`.

### Tests that CI does not run

CI has no GPU, so these skip there ("skipped" in their output). They need Linux, an NVIDIA GPU of compute
capability 7.0 or newer and its driver, CuPy for the Python ones, and nvCOMP for its cases. In a clone:

```sh
python -m pip install "nvidia-libnvcomp-cu12>=5,<7" "cupy-cuda12x[ctk]"   # [ctk]: CUDA libraries CuPy loads (CuPy 14: Python 3.10+)
export CPPTIFF_NVCOMP_LIBRARY=$(python -c "import site; print(site.getsitepackages()[0])")/nvidia/libnvcomp/lib64/libnvcomp.so.6
```

The C++ tests and MATLAB need that variable; without it they try only `libnvcomp.so.6` and `.5` on the loader's path.

| Tests | Need | Run |
|---|---|---|
| C++ GPU: `gpu`, `gpucapture`, `gpuwrite`, `gpulost`, `gpulend`, `gpuwarm*`, `gpumem*`, `gpufork_*`, `nvcomp_*` | the build above | `ctest --test-dir build --output-on-failure -R 'gpu|nvcomp'` |
| Python GPU part of the suite | CuPy; PyTorch for the lending checks, else skipped | the Python test line above |
| GPU work set aside after timeouts (~8 min; with two GPUs visible, also that the other GPU goes on) | CuPy with `[ctk]` (cuBLAS), PyTorch | `PYTHONPATH=python python python/tests/gpu_lost_work.py <dir>` |
| pinned memory GPU reads keep | CuPy | `PYTHONPATH=python python python/tests/gpu_pinned_trim.py <dir>` |
| GPU calls in forked children | CuPy | `PYTHONPATH=python python python/tests/pyfork_gpu.py <dir> clean` (and `cudaparent`) |
| MATLAB GPU sections (11, 12 of test_matlab.m) | Parallel Computing Toolbox | the MATLAB line under "Test" (it builds the GPU MEX files too) |
| release archives: build paths, symbol versions, names shared with cpp-zarr | the archives; both libraries | `python3 .github/scripts/check_release_paths.py <archive>`; `python3 .github/scripts/check_release_abi.py --max GLIBCXX_3.4.28 --max CXXABI_1.3.12 <archive>`; `bash .github/scripts/check_shared_exports.sh <libcppTiff> <cpp-zarr's library>` |

Run the GPU rows after a change to GPU code (`src/gpu/`, `src/gpu*tiff.cpp`, `*gpumex.cpp`, the wrappers' GPU parts)
and before a release.

### CI

- `.github/workflows/tests.yml`: every push (branches and tags), pull requests, by hand; about 5 minutes. Jobs:
  license copies and this file's check; C++ and Python on ubuntu-24.04 (Python 3.12, 3.15, 3.14t, 3.15t), macos-15,
  windows-2025 (build, the build-path and export checks, CTest, the Python tests); C++ and the export check with the
  release's Windows GCC 12.2; MATLAB R2024b tests on the three systems. Every job gates; it builds no release.

### Conventions

- The library exports its own functions and libtiff's (the Windows DLL: libtiff's API as libtiff.def lists it, a
  subset; `CPPTIFF_WINDOWS_EXPORTS=OFF` exports everything, as up to 1.9.0): define a function it exports
  with `CPPTIFF_API` (`src/apiexport.h`) and name it in `own_api` in `.github/scripts/check_exports.sh`, which with
  `check_build_paths.sh` fails on anything else, and on build-machine paths.
- The Linux wheel image pinned in `python/pyproject.toml` changes only together with cpp-zarr's (one shared libgomp).
- A commit message is one sentence, past tense: what changed and why, with its measurements. Branches: `main`, `dev`.

### Releases

- The version is in `CMakeLists.txt` (`project(... VERSION ...)`) and `python/setup.py` (`version=`), and in this
  file's "Checked against release" line.
- A release is a tag `vX.Y.Z`, a GitHub release with notes and the MATLAB archives, and wheels on PyPI; a CI/build
  server builds the archives and wheels (cibuildwheel settings in `python/pyproject.toml`). Agents prepare a
  release; tagging, uploading and publishing happen only on a maintainer's go for that release.

## Never

- Never commit data files, credentials, or a site's host names, paths, user names or dataset names.
- Never call libtiff directly from a MEX file: it binds to MATLAB's own libtiff (`mexSrc/getimagesizemex.cpp`).
- Never tag, publish or upload without a maintainer's go for that release; never force-push.
- Never add a `CLAUDE.md` or an `AGENTS.override.md`: tools would read it in place of this file.

<!-- agents-md: template 1; modules: gpu compute -->
