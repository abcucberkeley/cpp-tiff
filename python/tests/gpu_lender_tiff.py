"""gpu_lender.py, the tests that cpp-tiff and cpp-zarr share of the two functions with which a GPU read borrows idle memory (python/lender.h,
python/threads_at_rest.h, python/steptimes.h, python/cpptiff/_threads_at_rest.py), on this library's binding and wrapper: without a GPU, on Linux, with g++ or $CXX,
from a clone. Run by test_python.py, or by hand: PYTHONPATH=python python python/tests/gpu_lender_tiff.py [W1 ...]. Its checks are listed there.

gpu_lender.py and lender_library.cpp are the same files in both libraries and name cpp-zarr's things. Here they run unchanged, copied into a folder
that has what they ask for: gpureadzarr.h, by which the stand-in library takes this library's reads (gpuReadTiff) too, and a package cppzarr that is
cpptiff by other names.

Some of them compare times of a few milliseconds, of threads that have to run at the same time: they want a machine with 4 free CPUs. Every test is
judged here: one that is not, one that is left out (gpu_lender_groups.txt) and one that fails end in exit code 1. Only with CPPZARR_TEST_TIMES=0, for
machines shared with others as GitHub's, are times that fail while the machine is busy not judged. The last line names those, and what passed only when it was
measured again."""
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
SECONDS = 1800
# The variables of cpp-zarr's that the shared files name: the wrapper's, by the names that it reads here, and the tests' own, which are the same here
NAMES = {
    'CPPZARR_GPU_LEND': 'CPPTIFF_GPU_LEND',
    'CPPZARR_GPU_PROFILE': 'CPPTIFF_GPU_PROFILE',
}
SAME = {'CPPZARR_TEST_ENDS', 'CPPZARR_TEST_JUDGE_ALL', 'CPPZARR_TEST_LOOKS', 'CPPZARR_TEST_TIMES'}

HEADER = r'''// (written by gpu_lender_tiff.py: gpureadtiff.h by the names that lender_library.cpp has for things)
#ifndef GPUREADZARR_H
#define GPUREADZARR_H
#include "gpureadtiff.h"
typedef GpuTiffScratch GpuZarrScratch;
struct GpuRegion { std::vector<uint64_t> start, end; void* out; };
uint8_t gpuReadZarr(std::vector<GpuRegion> &regions, const bool, void* stream, const int threads, std::string &err, const bool, GpuZarrScratch* scratch);
// The text of the last exception that escaped a read of this thread's
std::string& thrown(){ static thread_local std::string text; return text; }
extern "C" const char* gpuLenderThrown(){ return thrown().c_str(); }
// Whether the binding calls the function below: how often it was called so far, and whether the next calls only count. (With another signature than
// gpureadtiff.h's it would be a function of its own, beside the library's, which the binding then calls)
static long calls = 0;
static bool onlyCounts = false;
extern "C" long gpuLenderCalls(int only){ onlyCounts = only != 0; return calls; }
// What the binding calls: each file is a cube of one-byte samples, read whole
uint8_t gpuReadTiff(const std::vector<GpuTiffRead> &reads, const bool flipXY, void* stream, const int threads, std::string &err, GpuTiffScratch* scratch, const std::vector<uint64_t>*){
    if(onlyCounts){ calls++; return 0; }
    std::vector<GpuRegion> regions;
    for(const GpuTiffRead &r : reads){
        const uint64_t n = r.zRange.at(1)-r.zRange.at(0);
        regions.push_back({{0, 0, 0}, {n, n, n}, r.out});
    }
    // (the text of an exception, which this library's binding does not pass on)
    try { return gpuReadZarr(regions, !flipXY, stream, threads, err, false, scratch); }
    catch (const std::exception &e) { thrown() = e.what(); throw; }
}
#endif
'''

PACKAGE = r'''# (written by gpu_lender_tiff.py: cpptiff by the names that gpu_lender.py has for things)
# (abc and util before Loader is put in, since importlib.abc, as it is first imported, registers machinery's classes by their names)
import ctypes
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys
import types

import numpy as np

import cpptiff
from cpptiff import _threads_at_rest, cpptiffwrappers as cppzarrwrappers

binding = sys.modules['cpptiff.cpptiff']
# (None: a program that only imports the package, as W32's, has no stand-in library, and reads nothing)
thrown = getattr(ctypes.PyDLL(None), 'gpuLenderThrown', None)
MAY_RUN, ESCAPED = 'its work may still write into out', 'could not confirm that the GPU finished this read; its work may still write into out'
made = set()
# (both of the binding's calls of it, with no files, which touches no GPU, not in the library's own function either)
if thrown is not None:
    thrown.restype = ctypes.c_char_p
    calls = ctypes.PyDLL(None).gpuLenderCalls
    calls.restype = ctypes.c_long
    calls(1)
    binding.pybind11_gpu_borrows()
    binding.pybind11_read_tiff_gpu([], 'C', 0, 0, ([None] * 4, [], [], {}))
    if calls(0) != 2:
        os.write(1, b"FAIL the binding calls the library's own gpuReadTiff, not the stand-in's, whose signature in gpu_lender_tiff.py is not gpureadtiff.h's\n")
        os._exit(1)


def cube(path, n):
    # The file of n by n by n bytes that stands for the array at path
    name = path if n == 8 else f'{path}.{n}'
    if name not in made:
        cpptiff.write_tiff(name, np.zeros((n, n, n), np.uint8), compression='none', num_threads=1)
        made.add(name)
    return name


def write_zarr(path, data, **_):
    cube(path, len(data))


def reader(binding):
    read = binding.pybind11_read_tiff_gpu

    def pybind11_read_zarr_gpu(requests, order, numThreads=0, stream=0, lend=-1, scratchPtr=0, scratchBytes=0, holder=None, keep=None, kept=None, lender=None, box=None):
        # The read by this library's binding, and what cpp-zarr's would say of it: a read's error is a result there, in holder, and is not raised
        outcome, escaped = [None] * 5, False
        asks = [(cube(path, end[0]), [0, end[0]], ptr, typestr, shape) for path, start, end, ptr, typestr, shape in requests]
        try:
            read(asks, order, numThreads, stream, (outcome, [] if keep is None else keep, [] if kept is None else kept, {}), lend, scratchPtr, scratchBytes, lender, box)
            # (Python runs a pending handler here at the latest, and holder is filled all the same)
            for _ in range(3):
                pass
        except RuntimeError:
            if outcome[0] is None:
                raise
            escaped = type(outcome[0]) is str and ESCAPED in outcome[0]
        finally:
            if outcome[0] is not None and holder is not None:
                holder.append(None)
                if not escaped:
                    text = outcome[0] if type(outcome[0]) is str else ''
                    result = text, outcome[1], outcome[2], 0, False, False
                    holder.extend([MAY_RUN in text, result if lender is None else (*result, outcome[4])])
        if escaped:
            # (this library's binding says ESCAPED, by which it is known here, and not the exception's own text. That is the stand-in library's to say)
            raise RuntimeError(thrown().decode())
    # (gpu_lender.py finds the binding's file by it)
    pybind11_read_zarr_gpu.__module__ = 'cppzarr.cppzarr'
    return pybind11_read_zarr_gpu


class Wrapper(types.ModuleType):
    # (Python 3.14 and later take a module's own global in place of its class's property from the second look at one place on, unless the class has this)
    def __getattribute__(self, name):
        return super().__getattribute__(name)

    # (the function that gives the driver has another name here)
    @property
    def _lend_driver(self):
        return self._gpu_driver

    @_lend_driver.setter
    def _lend_driver(self, f):
        self._gpu_driver = f

    # (it reads this library's variables, for the profile and for lending)
    @property
    def _lend_env(self):
        return named


def named():
    ours = {name: os.environ.get(theirs) for theirs, name in NAMES.items()}
    was = {k: os.environ.pop(k, None) for k in ours}
    try:
        os.environ.update({k: v for k, v in ours.items() if v is not None})
        return vars(cppzarrwrappers)['_lend_env']()
    finally:
        for k, v in was.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


class Loader(importlib.machinery.ExtensionFileLoader):
    # A second module of the binding's file, by the name that it has in it
    def create_module(self, spec):
        if spec.name != 'other.cppzarr':
            return super().create_module(spec)
        return super().create_module(importlib.machinery.ModuleSpec('other.cpptiff', self, origin=self.path))

    def exec_module(self, module):
        super().exec_module(module)
        if self.name == 'other.cppzarr':
            module.pybind11_read_zarr_gpu = reader(module)


importlib.machinery.ExtensionFileLoader = Loader
sys.modules['cppzarr.cppzarr'], sys.modules['cppzarr.cppzarrwrappers'] = binding, cppzarrwrappers
cppzarrwrappers.__class__ = Wrapper
cppzarrwrappers.pybind11_read_zarr_gpu = reader(binding)
cppzarrwrappers.pybind11_gpu_asking, cppzarrwrappers.pybind11_gpu_clocks = binding.pybind11_gpu_asking, binding.pybind11_gpu_clocks
# (else imported by the first read, where CPPTIFF_GPU_LEND is not set)
cppzarrwrappers._threads_at_rest = _threads_at_rest
'''


def judged(lines, code, strict):
    # What gpu_lender.py's output and exit code say: what is wrong, its groups, what was not judged, what passed only when measured again. (It prints FAIL at each
    # try. Its last line has what failed in the end)
    wrong, groups, unjudged, fails, last = [], [], [], [], None
    for line in lines:
        few = re.match(r' *\(not judged, (\d+) failed', line)
        if line.startswith('FAIL'):
            fails.append(line[5:].split(':')[0])
        elif few:
            unjudged += fails[-int(few.group(1)):]
        elif line.startswith('skipped'):
            wrong.append(line)
        elif line.startswith('seconds: '):
            groups = re.findall(r'(\w+) \d+(?:,|$)', line[9:])
        elif line.startswith('cppzarr lender tests '):
            last = line[21:]
    if last is None:
        wrong += ['it did not come to its end'] + fails
    elif last.startswith('FAILED: '):
        wrong += json.JSONDecoder().raw_decode(last[8:])[0] or ['its last line']
    elif not last.startswith('PASSED'):
        wrong.append(last)
    again = [f for f in dict.fromkeys(fails) if f not in unjudged and not any(w.startswith(f) for w in wrong)]
    if strict:
        wrong += [f'not judged: {f}' for f in unjudged]
    if code:
        wrong.append(f'exit code {code}')
    return wrong, groups, unjudged, again


def unknown():
    # The names in the shared files that are in neither list: what they set or read would be missed without a word
    found = set()
    for name in ('gpu_lender.py', 'lender_library.cpp'):
        with open(os.path.join(HERE, name), encoding='utf-8') as f:
            found |= set(re.findall(r'CPPZARR_\w*', f.read()))
    return sorted(found - set(NAMES) - SAME)


def main(only):
    if unknown():
        print(f'FAIL gpu_lender_tiff.py neither translates (NAMES) nor leaves alone (SAME) what the shared files name: {" ".join(unknown())}')
        return 1
    root = os.path.dirname(os.path.dirname(HERE))
    src, spec = os.path.join(root, 'src'), importlib.util.find_spec('cpptiff')
    if not sys.platform.startswith('linux') or not os.path.isdir(os.path.join(src, 'gpu')):
        print('skipped: needs Linux and src of a clone')
        return 0
    if shutil.which(shlex.split(os.environ.get('CXX') or 'g++')[0]) is None:
        print('skipped: no g++, and no $CXX')
        return 0
    lines, strict = [], os.environ.get('CPPZARR_TEST_TIMES') != '0'
    with tempfile.TemporaryDirectory() as tmp:
        tests, package, headers = [os.path.join(tmp, *p) for p in (('python', 'tests'), ('python', 'tests', 'cppzarr'), ('install', 'include'))]
        os.makedirs(package)
        os.makedirs(headers)
        os.symlink(src, os.path.join(tmp, 'src'))
        for name in ('gpu_lender.py', 'lender_library.cpp'):
            shutil.copy(os.path.join(HERE, name), tests)
        for name, text in ((os.path.join(headers, 'gpureadzarr.h'), HEADER), (os.path.join(package, '__init__.py'), f'NAMES = {NAMES}\n{PACKAGE}')):
            with open(name, 'w') as f:
                f.write(text)
        # (the package that this process would import, whatever its folder is called from there. And tests: W32's programs import cppzarr from a string)
        env = {k: v for k, v in os.environ.items() if not k.startswith('CPPTIFF_')}
        env.update(PYTHONPATH=os.pathsep.join([tests, os.path.dirname(os.path.dirname(os.path.abspath(spec.origin)))] + list(filter(None, [os.environ.get('PYTHONPATH')]))),
                   CPPZARR_TEST_TIMES=str(int(strict)), CPPZARR_TEST_JUDGE_ALL=str(int(strict)))
        child = subprocess.Popen([sys.executable, '-u', os.path.join(tests, 'gpu_lender.py'), *only], env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors='replace')
        over = threading.Timer(SECONDS, child.kill)
        over.start()
        try:
            for line in child.stdout:
                line = line.rstrip('\n')
                print(line.replace('cppzarr lender tests', 'gpu_lender.py'), flush=True)
                lines.append(line)
            wrong, groups, unjudged, again = judged(lines, child.wait(), strict)
        finally:
            over.cancel()
            child.kill()
            child.wait()
    # (beside a list in a file of its own: a group that a new gpu_lender.py leaves out, or adds, is noticed)
    with open(os.path.join(HERE, 'gpu_lender_groups.txt')) as f:
        listed = f.read().split()
    want = [g for g in listed if not only or g in only]
    reached = [x[5:] for x in lines if x.startswith('FAIL the binding calls')]
    if reached:
        # (then nothing else was looked at)
        wrong = reached[:1]
    elif sorted(groups) != sorted(want):
        wrong.append(f'the groups of gpu_lender_groups.txt: {sorted(set(want) ^ set(groups))}')
    if wrong and len(os.sched_getaffinity(0)) < 4:
        wrong.append(f'(this process has {len(os.sched_getaffinity(0))} CPUs, and the times want 4)')
    print('cpptiff lender tests ' + (f'FAILED: {wrong}' if wrong else f'PASSED ({len(groups)} groups)') +
          (f'; not judged on this machine: {unjudged}' if unjudged else '') + (f'; passed when measured again: {again}' if again else ''))
    return 1 if wrong else 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
