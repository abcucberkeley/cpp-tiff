#!/bin/bash
# The installed library exports none of its static C++ runtime (CMakeLists.txt's CPPTIFF_PRIVATE_RUNTIME), counted
# by demangled name, and still exports the libtiff API, whose headers are installed, and cpp-tiff's own. On Linux it
# also exports nothing of the zstd, libdeflate and zlib it bundles (CMakeLists.txt's --exclude-libs), whose names
# another copy of them loaded into the same process could otherwise bind to; on macOS, where they cannot, they are
# neither required nor checked. Nothing of the fork handling or of the GPU internals is exported, and on Linux no
# unique symbol (see below). The library exports each of cpp-tiff's own functions (own_api below), the same on
# every system.
# A Windows DLL (a library named *.dll, read with objdump -p on any system) exports nothing else at all
# (CMakeLists.txt's CPPTIFF_WINDOWS_EXPORTS): the functions of own_api and names of libtiff's API, the list libtiff
# keeps for its own Windows DLL (libtiff/libtiff.def, given second), so none of libtiff's internals, of libgcc's
# unwinder and thread-local storage, of the C++ runtime's templates or of the bundled libraries, all of which
# MinGW's linker exported from 1.9.0's DLL (938 names). On Linux too, every C++ name exported is a function of
# own_api: one that is exported there and not named here would be missing from the DLL without a word.
# A Python module given second exports no C++ symbol at all (macOS, where setup.py links it with its entry point
# alone exported).
# usage: check_exports.sh <installed library> [<Python module>]        (Linux, macOS)
#        check_exports.sh <libcppTiff.dll> <libtiff's libtiff.def>     (a Windows DLL)
set -u
export LC_ALL=C
lib=$1; mod=${2:-}; def=
case "$lib" in
    *.dll) kind=pe; def=$mod; mod= ;;
    *)     case "$(uname -s)" in Darwin) kind=macho ;; *) kind=elf ;; esac ;;
esac
# The names as Linux gives them (a Mach-O name has one more _ in front, taken off here), demangled by c++filt -n,
# which takes them as given: Apple's c++filt by default takes a leading _ off itself, and would leave every C++ name
# here mangled, so that no runtime name could be found. A DLL's are the names of its export table, the last word
# of each line of objdump's "[Ordinal/Name Pointer] Table" (64-bit Windows names have no _ in front)
case "$kind" in
    macho) exports(){ nm -gU "$1" | awk '{print $NF}' | sed 's/^_//'; } ;;
    pe)    exports(){ objdump -p "$1" | awk '/^\[Ordinal\/Name Pointer\] Table/ {t = 1; next}
                                              t && $1 ~ /^\[/ {t = 2; print $NF; next}
                                              t == 2 {exit}'; } ;;
    *)     exports(){ nm -D --defined-only "$1" | awk '{print $NF}' | sed 's/@.*//'; } ;;
esac
demangle(){ c++filt -n; }
builtin='(unsigned |signed )?(char|short|int|long|long long|bool|float|double|long double|void|wchar_t|char8_t|char16_t|char32_t|decltype\(nullptr\)|__int128|__float128)( const)?\*?'
runtime_re="^(std::|__gnu_cxx::|__cxxabiv1::|operator new|operator delete|(typeinfo|typeinfo name|vtable|VTT|construction vtable|guard variable|TLS init function|TLS wrapper function) for (std::|__gnu_cxx::|__cxxabiv1::|$builtin\$)|(non-)?virtual thunk to std::|covariant return thunk to std::|__cxa_|__gxx_personality|__dynamic_cast\$)"
# The check fails, rather than passing, if c++filt does not demangle here or the pattern misses the runtime's names
[ "$(echo _ZNSt9exceptionD1Ev | demangle)" = 'std::exception::~exception()' ] ||
    { echo "c++filt -n does not demangle _ZNSt9exceptionD1Ev here: $(echo _ZNSt9exceptionD1Ev | demangle)"; exit 1; }
for probe in 'std::exception::~exception()' 'virtual thunk to std::basic_ostream<char, std::char_traits<char> >::~basic_ostream()' \
             'typeinfo for char const*' '__cxa_throw'; do
    printf '%s\n' "$probe" | grep -qE "$runtime_re" || { echo "the runtime pattern misses $probe"; exit 1; }
done
# The names of the bundled zstd (its API, legacy decoders and the internals named like them; its few other global
# names, such as COVER_* and divsufsort, are hidden with the rest of its archive but not matched here), libdeflate and
# zlib (its API and the internals a static zlib leaves global), matched on the exported names as they are (C names, not mangled); the
# check fails if the pattern misses one of these probes or takes one of the names that must stay exported
bundled_re='^(ZSTD|HUF|FSE|ZBUFF|ZDICT|HIST_|POOL_|XXH|libdeflate_|deflate|inflate|crc32|adler32|compress|uncompress|zlib|zError|gz|ERR_getErrorString|get_crc_table|_tr_|zcalloc|zcfree|z_errmsg|_length_code|_dist_code)'
for probe in ZSTD_compress ZSTD_decompressStream ZSTDv07_decompress ZSTDMT_initCStream HUF_decompress HUFv05_decompress \
             FSE_decompress FSEv06_buildDTable ZBUFF_createCCtx ZBUFFv07_decompressContinue ZDICT_trainFromBuffer \
             libdeflate_alloc_compressor deflate deflateInit_ inflate inflateEnd crc32 crc32_z adler32 compress2 \
             uncompress zlibVersion zlibCompileFlags zError gzopen get_crc_table _tr_flush_block ERR_getErrorString; do
    printf '%s\n' "$probe" | grep -qE "$bundled_re" || { echo "the bundled-library pattern misses $probe"; exit 1; }
done
for keep in TIFFOpen TIFFReadDirectory TIFFGetField _TIFFmalloc _Z11getTiffInfoPKc lzwEncode lzwDecode; do
    printf '%s\n' "$keep" | grep -qE "$bundled_re" && { echo "the bundled-library pattern takes $keep"; exit 1; }
done
# cpp-tiff's own functions, by name (an overloaded one once): those defined with CPPTIFF_API (src/apiexport.h).
# expandTilde is not built on Windows.
own_api='DummyHandler callThreads folderExists folderExistsPath getDataType getImageSize getImageSizeZ getSampleFormat
         getSamplesPerPixel getTiffInfo gpuReadTiff gpuReadTiffAvailable gpuReadTiffSetNvcompLibrary gpuReleaseTiffBuffers
         gpuTiffGaveBack gpuTiffNothingSetAside gpuTiffNvcompVersion gpuTiffSetAsideOn gpuTiffRelaxCaptureMode gpuTiffRestoreCaptureMode gpuWriteTiff gpuWriteTiffAvailable
         imageJImGetZ isImageJIm lzwDecode lzwEncode mkdirPath mkdirRecursive readTiffParallel readTiffParallel2D
         readTiffParallel2DBak readTiffParallelBak readTiffParallelImageJ readTiffParallelInfo readTiffRefusal readTiffParallelWrapper
         readTiffParallelWrapperHelper readTiffParallelWrapperNoXYFlip readTiffParallelWrapperSet setCallThreads
         tiffOpenPath writeTiffParallel writeTiffParallelHelper writeTiffParallelWrapper writeTiffSingle'
[ "$kind" = pe ] || own_api="$own_api expandTilde"
[ -f "$lib" ] || { echo "no library at $lib"; exit 1; }
bad=0
all=$(exports "$lib")
if [ "$kind" = pe ]; then
    # (the table read whole: as many names as its header counts, in hexadecimal)
    count=$(objdump -p "$lib" | awk '/\[Name Pointer\/Ordinal\] Table/ {print $NF; exit}')
    [ -n "$all" ] && [ "$(printf '%s\n' "$all" | grep -c .)" -eq "$((16#${count:-0}))" ] ||
        { echo "$lib: read $(printf '%s' "$all" | grep -c .) names of an export table of ${count:-no} (hexadecimal)"; exit 1; }
    [ -f "$def" ] || { echo "usage: $0 <libcppTiff.dll> <libtiff's libtiff.def>: no libtiff.def at '$def'"; exit 1; }
    tiffapi=$(tr -s ' \t\r' '\n' < "$def" | grep -E '^_?TIFF[A-Za-z0-9_]*$' | sort -u)
    [ "$(printf '%s\n' "$tiffapi" | grep -c .)" -ge 150 ] || { echo "$def does not name libtiff's API"; exit 1; }
fi
names=$(printf '%s\n' "$all" | demangle)
runtime=$(printf '%s\n' "$names" | grep -E "$runtime_re")
n=$(printf '%s' "$runtime" | grep -c . || true)
echo "$lib: $(printf '%s\n' "$all" | grep -c .) exports, $n of the C++ runtime"
if [ "$n" -gt 0 ]; then printf '%s\n' "$runtime" | head -10; bad=1; fi
for api in TIFFOpen TIFFReadDirectory; do
    printf '%s\n' "$names" | grep -qx "$api" || { echo "$lib does not export $api"; bad=1; }
done
if [ "$kind" != macho ]; then
    bundled=$(printf '%s\n' "$all" | grep -E "$bundled_re")
    nb=$(printf '%s' "$bundled" | grep -c . || true)
    echo "$lib: $nb exports of the bundled zstd, libdeflate and zlib"
    if [ "$nb" -gt 0 ]; then printf '%s\n' "$bundled" | head -10; bad=1; fi
fi
# Nothing of the fork handling (src/forksafety.h) is exported, and on Linux no export is a "unique" symbol (GNU's
# binding for the statics of inline functions and of templates): the loader keeps one object for all the libraries
# of a process that export such a name, whatever -Bsymbolic says, so that a class of one name defined inline here
# and in another library (cpp-zarr has the same fork handling) would be one object for both, of whichever layout
forks=$(printf '%s\n' "$names" | grep -E 'cpptiff_fork|ForkSafety|RegionThread')
nf=$(printf '%s' "$forks" | grep -c . || true)
echo "$lib: $nf exports of the fork handling"
if [ "$nf" -gt 0 ]; then printf '%s\n' "$forks" | head -10; bad=1; fi
# Nothing of the GPU reads' and writes' internals (src/gpu, namespace ctcuda, and cpptiff_... of the headers shared
# with cpp-zarr; the host decoding and the prepared writes they use, src/stripdecode.h and src/preparedwrite.h) is
# exported, only their API (gpureadtiff.h, gpuwritetiff.h)
gpu=$(printf '%s\n' "$names" | grep -E 'ctcuda|cpptiff_|decodeStrip|decodeTile|writePreparedTiff|preparedStripRows|PreparedChunk')
ng=$(printf '%s' "$gpu" | grep -c . || true)
echo "$lib: $ng exports of the GPU internals"
if [ "$ng" -gt 0 ]; then printf '%s\n' "$gpu" | head -10; bad=1; fi
if [ "$kind" = elf ]; then
    unique=$(readelf -W --dyn-syms "$lib" | awk '$5 == "UNIQUE" && $7 != "UND" {print $8}')
    nu=$(printf '%s' "$unique" | grep -c . || true)
    echo "$lib: $nu unique exports"
    if [ "$nu" -gt 0 ]; then printf '%s\n' "$unique" | demangle | head -10; bad=1; fi
fi
# (cpp-tiff's own functions, found by their demangled names)
for api in $own_api; do
    printf '%s\n' "$names" | grep -q "^$api(" || { echo "$lib does not export $api(...)"; bad=1; }
done
# (and the overloads of the GPU read and write that take GPU memory lent for the call, GpuTiffScratch in gpureadtiff.h,
# the read's with the outputs' sizes after it)
for api in 'gpuReadTiff(|GpuTiffScratch*, std::' 'gpuWriteTiff(|GpuTiffScratch*)'; do
    printf '%s\n' "$names" | grep -F -- "${api%%|*}" | grep -qF -- "${api#*|}" || { echo "$lib does not export ${api%%|*}...${api#*|}"; bad=1; }
done
# Linux and Windows: every C++ name exported is one of those functions (on macOS the library also exports four
# functions of the C++ runtime that its list of names to keep private misses, the transaction clones of
# std::exception's and std::bad_exception's what() and destructors, so there this is not checked)
if [ "$kind" != macho ]; then
    cxxother=$(printf '%s\n' "$all" | grep '^_Z' | demangle | grep -vE "^($(echo $own_api | tr ' ' '|'))\\(")
    nx=$(printf '%s' "$cxxother" | grep -c . || true)
    echo "$lib: $nx C++ exports that are not cpp-tiff's functions"
    if [ "$nx" -gt 0 ]; then printf '%s\n' "$cxxother" | cut -c1-150 | head -10; bad=1; fi
fi
# A Windows DLL: every other name exported is a function of libtiff's API, and nothing of libgcc is exported (its
# unwinder and thread-local storage, which a DLL linked with -static-libgcc exported: programs linked to the DLL
# then took _Unwind_Resume and __emutls_get_address from it)
if [ "$kind" = pe ]; then
    cother=$(printf '%s\n' "$all" | grep -v '^_Z' | grep -vxF -f <(printf '%s\n' "$tiffapi"))
    nc=$(printf '%s' "$cother" | grep -c . || true)
    echo "$lib: $(printf '%s\n' "$all" | grep -v '^_Z' | grep -cxF -f <(printf '%s\n' "$tiffapi")) exports of libtiff's API, $nc other exports that are not C++ names"
    if [ "$nc" -gt 0 ]; then printf '%s\n' "$cother" | head -10; bad=1; fi
    libgcc=$(printf '%s\n' "$all" | grep -E '^(_Unwind_|__emutls_|_GCC_specific_handler|__gcc_personality|__(de)?register_frame)')
    nl=$(printf '%s' "$libgcc" | grep -c . || true)
    echo "$lib: $nl exports of libgcc"
    if [ "$nl" -gt 0 ]; then printf '%s\n' "$libgcc" | head -10; bad=1; fi
fi
# The GPU API's names all say Tiff (or tiff): cpp-zarr exports gpuReleaseBuffers() and its own GPU functions, and a
# process can load both libraries into one lookup scope (on Linux, where a call can then bind to the other's)
gpuapi=$(printf '%s\n' "$names" | grep -E '^gpu[A-Za-z0-9_]*\(' | grep -v -E '^gpu[A-Za-z0-9_]*[Tt]iff[A-Za-z0-9_]*\(')
nga=$(printf '%s' "$gpuapi" | grep -c . || true)
echo "$lib: $nga GPU API exports without Tiff in their names"
if [ "$nga" -gt 0 ]; then printf '%s\n' "$gpuapi" | head -10; bad=1; fi
if [ -n "$mod" ]; then
    [ -f "$mod" ] || { echo "no module at $mod"; exit 1; }
    cxx=$(exports "$mod" | grep -c '^_Z' || true)
    echo "$mod: $(exports "$mod" | grep -c .) exports, $cxx of C++"
    if [ "$cxx" -gt 0 ]; then exports "$mod" | grep '^_Z' | demangle | head -10; bad=1; fi
fi
exit $bad
