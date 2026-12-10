#ifndef CPPTIFF_APIEXPORT_H
#define CPPTIFF_APIEXPORT_H

// CPPTIFF_API goes before the definition of every function the library exports (internal to the library, not
// installed: programs that call the library need nothing of it).
// Windows: a DLL built by MinGW exports every global name in it unless some name is marked for export, and then
// only the marked ones. So the DLL exports the functions defined with CPPTIFF_API, and of the libtiff built into
// it the functions of libtiff's API, which CMakeLists.txt lists for the linker (CPPTIFF_WINDOWS_EXPORTS there,
// which also defines CPPTIFF_DLL_EXPORTS), and nothing else: not the GPU internals (src/gpu, stripdecode.h,
// preparedwrite.h), the C++ runtime's templates, libgcc's unwinder or the bundled zstd, libdeflate and zlib,
// which 1.9.0's DLL exported with everything else (938 names).
// Linux and macOS: empty. There the library exports what is not hidden (#pragma GCC visibility in the internal
// headers, and the linker's lists in CMakeLists.txt), so a function is exported on all three systems when it is
// defined with CPPTIFF_API and declared outside those hidden blocks. .github/scripts/check_exports.sh holds the
// list of them and fails on a library that exports another function of cpp-tiff's or lacks one.
#if defined(_WIN32) && defined(CPPTIFF_DLL_EXPORTS)
#define CPPTIFF_API __declspec(dllexport)
#else
#define CPPTIFF_API
#endif

#endif
