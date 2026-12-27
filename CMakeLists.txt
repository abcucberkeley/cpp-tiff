cmake_minimum_required(VERSION 3.18)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED True)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_FLAGS "-Wall -Wextra")
set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g -O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")

project(
  cpp-tiff
  VERSION 1.10.0
  LANGUAGES CXX)

# Set the RPATH to $ORIGIN when installing if applicable, and only that: entries the toolchain itself adds when
# linking (a Spack-built GCC adds its own lib64) are left out of installed libraries (CMake 3.16 and later), which
# find the GCC runtime next to them, as the release folders ship it, or as the system has it (libcppTiff needs
# nothing newer than GCC 4.5's libgomp). $ORIGIN only on ELF systems (Linux): macOS's dyld does not know it (its
# own is @loader_path), so there it was an LC_RPATH entry that found nothing.
if(UNIX AND NOT APPLE)
    set(CMAKE_INSTALL_RPATH $ORIGIN)
endif()
set(CMAKE_INSTALL_REMOVE_ENVIRONMENT_RPATH TRUE)

# No absolute path of the machine that builds it in the library: __FILE__ (libtiff's tif_dir.c uses it) and debug
# information name the source files relative to the source and build folders, and to dependencies' sources given
# with FETCHCONTENT_SOURCE_DIR_* (for every target, the dependencies' too, so set before they are added). With GCC
# the last option that matches wins, so the more specific folders come later.
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag("-ffile-prefix-map=${CMAKE_SOURCE_DIR}=." CPPTIFF_HAS_FILE_PREFIX_MAP)
if(CPPTIFF_HAS_FILE_PREFIX_MAP)
    set(CPPTIFF_PREFIX_MAPS "${CMAKE_SOURCE_DIR}=." "${CMAKE_BINARY_DIR}=.")
    foreach(dep TIFF ZLIB ZSTD LIBDEFLATE)
        if(FETCHCONTENT_SOURCE_DIR_${dep})
            get_filename_component(depDir "${FETCHCONTENT_SOURCE_DIR_${dep}}" ABSOLUTE)
            string(TOLOWER ${dep} depName)
            list(APPEND CPPTIFF_PREFIX_MAPS "${depDir}=./_deps/${depName}-src")
        endif()
    endforeach()
    foreach(map ${CPPTIFF_PREFIX_MAPS})
        add_compile_options("-ffile-prefix-map=${map}")
    endforeach()
endif()

# OpenMP is Required
find_package(OpenMP REQUIRED)

include(FetchContent)

# zlib's static target builds libz.a on Unix; MinGW/MSYS uses a different name.
if(UNIX)
set(ZLIB_STATIC_NAME "libz.a")
else()
set(ZLIB_STATIC_NAME "libzlibstatic.a")
endif()

set(SKIP_INSTALL_ALL ON CACHE BOOL "" FORCE)

# Every dependency is fetched from its first URL, or from the next when one fails or
# sends nothing for 60 seconds: the later URLs are mirrors serving the same tarball
# (GitHub's release downloads failed for one CI job twice in a row, and
# download.osgeo.org answered 502 for most of a day), and the hash pins its bytes
# whichever URL it comes from
set(DEPS_DOWNLOAD_OPTIONS)
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.19)
    list(APPEND DEPS_DOWNLOAD_OPTIONS INACTIVITY_TIMEOUT 60)
endif()

# zlib: fetched at configure time instead of vendored. Building it in-tree renames
# the source zconf.h -> zconf.h.included on every configure, dirtying the repo.
set(ZLIB_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
FetchContent_Declare(zlib
    URL      https://github.com/madler/zlib/releases/download/v1.3.1/zlib-1.3.1.tar.gz
             https://zlib.net/fossils/zlib-1.3.1.tar.gz
             https://distfiles.gentoo.org/distfiles/c7/zlib-1.3.1.tar.gz
    URL_HASH SHA256=9a93b2b7dfdac77ceba5a558a580e74667dd6fede4585b91eefb60f03b72df23
    ${DEPS_DOWNLOAD_OPTIONS}
)
FetchContent_MakeAvailable(zlib)
set_property(TARGET zlibstatic PROPERTY POSITION_INDEPENDENT_CODE ON)

# libdeflate: fetched too. We only need the static library for libtiff -- not its
# gzip CLI (whose install rule fails) or its shared lib.
set(LIBDEFLATE_BUILD_GZIP OFF CACHE BOOL "" FORCE)
set(LIBDEFLATE_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
FetchContent_Declare(libdeflate
    URL      https://github.com/ebiggers/libdeflate/releases/download/v1.25/libdeflate-1.25.tar.gz
             https://distfiles.macports.org/libdeflate/libdeflate-1.25.tar.gz
             https://sources.buildroot.net/libdeflate/libdeflate-1.25.tar.gz
    URL_HASH SHA256=fed5cd22f00f30cc4c2e5329f94e2b8a901df9fa45ee255cb70e2b0b42344477
    ${DEPS_DOWNLOAD_OPTIONS}
)
FetchContent_MakeAvailable(libdeflate)
set_property(TARGET libdeflate_static PROPERTY POSITION_INDEPENDENT_CODE ON)

# zstd: fetched at configure time instead of vendored. Its CMake lives under build/cmake.
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
# zstd 1.6.0 builds no decoders for its pre-1.0 formats by default; forced, so that a build folder configured
# with an older zstd (whose default built them) does not keep them in its cache
set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
FetchContent_Declare(zstd
    URL      https://github.com/meta/zstd/releases/download/v1.6.0/zstd-1.6.0.tar.gz
             https://distfiles.gentoo.org/distfiles/45/zstd-1.6.0.tar.gz
             https://sources.buildroot.net/zstd/zstd-1.6.0.tar.gz
    URL_HASH SHA256=2ba599ae2a257976278e7e71e998433a387bfd18aa7b78678229fd5d84f5e9b8
    ${DEPS_DOWNLOAD_OPTIONS}
    SOURCE_SUBDIR build/cmake
)
FetchContent_MakeAvailable(zstd)
set(ZSTD_DIR "${zstd_SOURCE_DIR}")
set_property(TARGET libzstd_static PROPERTY POSITION_INDEPENDENT_CODE ON)
# libtiff's ZSTDCodec.cmake enables zstd when the target zstd::libzstd_static exists,
# and ALIASes it to ZSTD::ZSTD. Otherwise it runs a configure-time link test against
# libzstd.a, which isn't built yet in a clean build. Provide it as an imported target
# (a plain alias can't be re-aliased) pointing at the static lib FetchContent builds.
if(NOT TARGET zstd::libzstd_static)
    add_library(zstd::libzstd_static STATIC IMPORTED GLOBAL)
    set_target_properties(zstd::libzstd_static PROPERTIES
        IMPORTED_LOCATION "${zstd_BINARY_DIR}/lib/libzstd.a"
        INTERFACE_INCLUDE_DIRECTORIES "${zstd_SOURCE_DIR}/lib")
endif()

# Add libtiff (fetched at configure time; finds its deps via the cache vars below)
include_directories(${ZSTD_DIR}/lib)
# zconf.h is generated into the binary dir, so list both dirs for libtiff's FindZLIB.
set(ZLIB_INCLUDE_DIR  "${zlib_SOURCE_DIR};${zlib_BINARY_DIR}" CACHE STRING "" FORCE)
set(ZLIB_LIBRARY  ${zlib_BINARY_DIR}/${ZLIB_STATIC_NAME} CACHE STRING "" FORCE)
set(Deflate_INCLUDE_DIR  ${libdeflate_SOURCE_DIR} CACHE STRING "" FORCE)
set(Deflate_LIBRARY  ${libdeflate_BINARY_DIR}/libdeflate.a CACHE STRING "" FORCE)
set(ZSTD_INCLUDE_DIR  ${ZSTD_DIR}/lib CACHE STRING "" FORCE)
set(ZSTD_LIBRARY  ${zstd_BINARY_DIR}/lib/libzstd.a CACHE STRING "" FORCE)
set(tiff-tools OFF CACHE BOOL "" FORCE)
set(tiff-tests OFF CACHE BOOL "" FORCE)
set(tiff-contrib OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
# Disable jpeg and lzma until I can add the dependencies
set(jpeg OFF CACHE BOOL "" FORCE)
set(lzma OFF CACHE BOOL "" FORCE)
set(jbig OFF CACHE BOOL "" FORCE)
set(webp OFF CACHE BOOL "" FORCE)
set(lerc OFF CACHE BOOL "" FORCE)
FetchContent_Declare(tiff
    URL      https://download.osgeo.org/libtiff/tiff-4.7.1.tar.gz
             https://ftp.osuosl.org/pub/blfs/conglomeration/tiff/tiff-4.7.1.tar.gz
    URL_HASH SHA256=f698d94f3103da8ca7438d84e0344e453fe0ba3b7486e04c5bf7a9a3fabe9b69
    ${DEPS_DOWNLOAD_OPTIONS}
)
FetchContent_MakeAvailable(tiff)
set(LIBTIFF_DIR "${tiff_SOURCE_DIR}")
# libtiff's own fix b7b8eac52 (its issue 930, "tif_zip: fall back to zlib on LIBDEFLATE_INSUFFICIENT_SPACE"), which no
# release up to 4.7.2 has: libdeflate stops at the first piece of a strip's data that does not fit any more, without
# writing it, and libtiff called that a success, with the rest of the caller's buffer as it was. zlib now decodes such
# a strip: a damaged one, or a sound short last strip stored with all its rows. To be removed with the first libtiff that has it.
# The change is made in a copy in the build folder, compiled in the file's place (under a name of its own, so that no object
# of the other is taken for it): the sources may be a user's own (FETCHCONTENT_SOURCE_DIR_TIFF), and are only read.
file(READ "${LIBTIFF_DIR}/libtiff/tif_zip.c" CPPTIFF_TIF_ZIP)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${LIBTIFF_DIR}/libtiff/tif_zip.c")
string(REPLACE "(size_t)occ, NULL);\n\n            tif->tif_rawcp += tif->tif_rawcc;\n"
       "(size_t)occ, NULL);\n\n            if (res == LIBDEFLATE_INSUFFICIENT_SPACE)\n                break; /* cpp-tiff: zlib decodes it */\n            tif->tif_rawcp += tif->tif_rawcc;\n"
       CPPTIFF_TIF_ZIP "${CPPTIFF_TIF_ZIP}")
# A second change, cpp-tiff's own, to stay when the first is removed: zlib stops where the strip or tile is full. Damaged data
# that are longer than their strip were never decoded to their end, where the checksum is, and gave wrong pixels without an
# error. The rest is now decoded and thrown away: an error in it, or a wrong checksum, fails the strip. Data that just stop
# (no checksum) are still read if they hold the strip and nothing more, or a short last strip with all its rows. A rest of more
# than 16 whole strips and 64 KiB fails it too: a small file could keep a reader busy for hours.
# A short last strip stored with all its rows, as some writers do, would cost sound files time, up to twice as much with two
# strips an image. So where a strip (the last one, or the only one) could hold rows beyond the image's for more than 2 % of them,
# its rest is decoded for up to 2 % of the image: one that ends in there is checked like every other, and one that goes on is
# read without the check, whether a writer filled it up or it is damaged.
# (total_out is 32 bits on Windows: a strip of 4 GiB or more is not checked there)
string(REPLACE "    tif->tif_rawcp = sp->stream.next_in;\n\n    return (1);\n" [=[
    /* cpp-tiff: the strip or tile is full, and its data are decoded to their end */
    {
        const uint32_t rps = tif->tif_dir.td_rowsperstrip;
        const uint32_t length = tif->tif_dir.td_imagelength;
        const uint32_t row = isTiled(tif) ? 0 : tif->tif_row % rps;
        const uint32_t left = isTiled(tif) ? 0 : length - (tif->tif_row - row);
        /* (a strip is read whole, from its first row, or row by row up to its last; the sizes take time beside narrow rows) */
        const int last = row == 0 || row + 1 == rps || row + 1 == left;
        const uint64_t size = !last ? 0 : isTiled(tif) ? TIFFTileSize64(tif) : TIFFVStripSize64(tif, left < rps ? left : rps);
        if (last && size == sp->stream.total_out)
        {
            const uint64_t full = rps == (uint32_t)-1 ? length : rps;
            const int unchecked = !isTiled(tif) && left < full && (full - left) * 50 > length;
            const uint64_t most = unchecked ? TIFFVStripSize64(tif, length) / 50
                                            : 16 * (isTiled(tif) ? size : TIFFVStripSize64(tif, length < rps ? length : rps)) + 65536;
            uint8_t rest[16384];
            uint64_t more = 0;
            int state;
            do
            {
                const uInt room = most + 1 - more < sizeof(rest) ? (uInt)(most + 1 - more) : (uInt)sizeof(rest);
                const uInt avail_in_before = TIFF_CLAMP_UINT64_TO_INT32_MAX(tif->tif_rawcc);
                sp->stream.avail_in = avail_in_before;
                sp->stream.next_out = rest;
                sp->stream.avail_out = room;
                state = inflate(&sp->stream, Z_PARTIAL_FLUSH);
                tif->tif_rawcc -= (avail_in_before - sp->stream.avail_in);
                more += room - sp->stream.avail_out;
            } while (state == Z_OK && more <= most);
            /* (Z_BUF_ERROR: the data stop with no end; Z_OK: more than most) */
            if (state != Z_STREAM_END && !(unchecked && state == Z_OK) &&
                (state != Z_BUF_ERROR ||
                 (more != 0 && (isTiled(tif) || size + more != TIFFVStripSize64(tif, rps)))))
            {
                TIFFErrorExtR(tif, module, "Decoding error after scanline %lu, %s",
                              (unsigned long)tif->tif_row,
                              state == Z_OK ? "the data go on after the strip or tile"
                              : state == Z_BUF_ERROR ? "the data stop without their end" : SAFE_MSG(sp));
                sp->read_error = 1;
                return (0);
            }
        }
    }

    tif->tif_rawcp = sp->stream.next_in;

    return (1);
]=] CPPTIFF_TIF_ZIP "${CPPTIFF_TIF_ZIP}")
set(CPPTIFF_TIF_ZIP_C "${tiff_BINARY_DIR}/cpptiff/tif_zip.c")
get_target_property(CPPTIFF_TIFF_SOURCES tiff SOURCES)
list(TRANSFORM CPPTIFF_TIFF_SOURCES REPLACE "^(.*/)?tif_zip\\.c$" "${CPPTIFF_TIF_ZIP_C}")
if(NOT CPPTIFF_TIF_ZIP MATCHES "cpp-tiff: zlib decodes it" OR NOT CPPTIFF_TIF_ZIP MATCHES "cpp-tiff: the strip or tile is full" OR NOT CPPTIFF_TIF_ZIP_C IN_LIST CPPTIFF_TIFF_SOURCES)
    message(FATAL_ERROR "libtiff's tif_zip.c is not the one these changes were made for. If this libtiff has the fix b7b8eac52 (issue 930), remove the first of them")
endif()
set(CPPTIFF_TIF_ZIP_OLD "")
if(EXISTS "${CPPTIFF_TIF_ZIP_C}")
    file(READ "${CPPTIFF_TIF_ZIP_C}" CPPTIFF_TIF_ZIP_OLD)
endif()
if(NOT "${CPPTIFF_TIF_ZIP}" STREQUAL "${CPPTIFF_TIF_ZIP_OLD}") # (written again, it would be compiled again)
    file(WRITE "${CPPTIFF_TIF_ZIP_C}" "${CPPTIFF_TIF_ZIP}")
endif()
set_property(TARGET tiff PROPERTY SOURCES ${CPPTIFF_TIFF_SOURCES})
include_directories(${tiff_BINARY_DIR}/libtiff)
set_property(TARGET tiff PROPERTY POSITION_INDEPENDENT_CODE ON)
add_dependencies(tiff zlibstatic)
add_dependencies(tiff libdeflate_static)
add_dependencies(tiff libzstd_static)


set(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")

# (GPU reads: the CUDA driver and nvCOMP are loaded at run time, so they need nothing to build)
add_library(cppTiff_shared SHARED ${SRC_DIR}/helperfunctions.cpp ${SRC_DIR}/pathutil.cpp ${SRC_DIR}/appendtiff.cpp ${SRC_DIR}/lzwencode.cpp ${SRC_DIR}/lzwdecode.cpp ${SRC_DIR}/parallelreadtiff.cpp ${SRC_DIR}/parallelwritetiff.cpp ${SRC_DIR}/forksafety.cpp
            ${SRC_DIR}/gpureadtiff.cpp ${SRC_DIR}/gpuwritetiff.cpp ${SRC_DIR}/gpu/cudaapi.cpp ${SRC_DIR}/gpu/gpucommon.cpp)
# Windows: the library stays loaded until the process ends (src/winruntime.cpp)
if(WIN32)
    target_sources(cppTiff_shared PRIVATE ${SRC_DIR}/winruntime.cpp)
endif()
set_target_properties(cppTiff_shared PROPERTIES OUTPUT_NAME cppTiff)
# Every function of the library starts on a 64-byte boundary, so its speed
# depends on its own code only. Without it, the LZW codecs ran 2-6% faster or
# slower on Skylake and Ice Lake nodes when changes to other functions moved
# them within their cache lines (the 1.7.3 code was the same in both builds).
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    target_compile_options(cppTiff_shared PRIVATE -falign-functions=64)
endif()
add_dependencies(cppTiff_shared zlibstatic)
add_dependencies(cppTiff_shared libdeflate_static)
add_dependencies(cppTiff_shared libzstd_static)
add_dependencies(cppTiff_shared tiff)

file(GLOB LIBTIFF_HEADERS "${LIBTIFF_DIR}/libtiff/*.h")

set_target_properties(cppTiff_shared PROPERTIES PUBLIC_HEADER "${LIBTIFF_HEADERS};${tiff_BINARY_DIR}/libtiff/tiffconf.h;${tiff_BINARY_DIR}/libtiff/tiffvers.h;${SRC_DIR}/helperfunctions.h;${SRC_DIR}/lzwencode.h;${SRC_DIR}/parallelreadtiff.h;${SRC_DIR}/parallelwritetiff.h;${SRC_DIR}/gpureadtiff.h;${SRC_DIR}/gpuwritetiff.h")

# Include the header files
target_include_directories(cppTiff_shared PRIVATE
    ${zlib_SOURCE_DIR}
	${zlib_BINARY_DIR}
	${libdeflate_SOURCE_DIR}
	${ZSTD_DIR}/lib   
	${LIBTIFF_DIR}/libtiff
)

# Link against the libraries
target_link_libraries(cppTiff_shared PRIVATE
    ${tiff_BINARY_DIR}/libtiff/libtiff.a
    ${zlib_BINARY_DIR}/${ZLIB_STATIC_NAME}
    ${libdeflate_BINARY_DIR}/libdeflate.a
    ${zstd_BINARY_DIR}/lib/libzstd.a
    -static-libstdc++
    OpenMP::OpenMP_CXX
    # (dlopen, for the GPU reads' CUDA driver and nvCOMP)
    ${CMAKE_DL_LIBS}
)

# Bind the library's own calls to its static libtiff, zstd, zlib and libdeflate.
# Otherwise on Linux, once the host has loaded another libtiff into its global
# scope (MATLAB does when Tiff or imread runs), that libtiff's functions and
# codec table are used instead, and zstd reads fail or crash. The symbols stay
# exported for programs that call libtiff through this library. macOS and
# Windows already bind a library's calls to its own definitions.
# On Linux the library unwinds exceptions with the system's libgcc_s rather
# than a static copy of its own: with -Bsymbolic, an exception thrown inside it
# (std::async failing at a thread limit, or running out of memory) was unwound
# by that private copy, and a caller catching it with its own C++ runtime
# (Python, a C++ program) aborted instead.
# On Linux the zstd, libdeflate and zlib compiled into the library are not exported either (whatever
# CPPTIFF_PRIVATE_RUNTIME is set to; ld adds these archives to the ones that option names): in a process that
# loads another copy of one of them (another Python module, a MATLAB toolbox), ELF's single namespace could bind
# that copy's callers to this one, a different version with different internals. libtiff stays exported: the tests
# and older mex files call it through this library. macOS and Windows do not bind one image's calls to another's
# copy: macOS is left as it is, and the Windows DLL exports none of them either, as it exports only what
# CPPTIFF_WINDOWS_EXPORTS below names.
if(UNIX AND NOT APPLE)
    target_link_options(cppTiff_shared PRIVATE "-Wl,-Bsymbolic" "LINKER:--exclude-libs,libzstd.a:libdeflate.a:libz.a")
else()
    target_link_libraries(cppTiff_shared PRIVATE -static-libgcc)
endif()

# CPPTIFF_PRIVATE_RUNTIME (Linux and macOS, on by default): the library's static C++ runtime is kept out of its
# exports, the runtime's own archives and the runtime's templates the library's sources instantiate. Exported,
# programs and Python modules with a C++ runtime of their own bound some of its symbols to the library's copy
# (1.7.3's macOS wheel's module bound 39, std::current_exception among them, while it kept 268 of its own): two
# runtimes in one process, each with its own exception and locale state, and stream and locale calls that crossed
# between them aborted without a message; and on macOS the loader merges the exported weak definitions of one name
# across every image a process loads, so that template code of the runtime could run another image's copy on that
# copy's state. The libtiff API, whose headers are installed, stays exported. (cpp-zarr has the same
# option.) A build that gives this target a version script of its own turns the option off: GNU ld takes one
# anonymous version script ("anonymous version tag cannot be combined with other version tags"). The patterns are
# mangled names: std's, its short forms (Sa, Sb, Ss, Si, So, Sd), its typeinfo, vtables, guards and thunks,
# __gnu_cxx's, __cxxabiv1's, the typeinfo of built-in types, operator new and delete, and the C++ ABI's C functions.
option(CPPTIFF_PRIVATE_RUNTIME "Keep the library's static C++ runtime private (Linux and macOS)" ON)
set(CPPTIFF_RUNTIME_SYMBOLS
    "_ZNSt*" "_ZNKSt*" "_ZSt*" "_ZTISt*" "_ZTSSt*" "_ZTVSt*" "_ZTTSt*" "_ZGVZNSt*" "_ZGVNSt*" "_ZGVZNKSt*"
    "_ZTINSt*" "_ZTSNSt*" "_ZTVNSt*" "_ZTTNSt*" "_ZTHSt*" "_ZTWSt*" "_ZTHNSt*" "_ZTWNSt*"
    "_ZNSa*" "_ZNKSa*" "_ZNSb*" "_ZNKSb*" "_ZNSs*" "_ZNKSs*" "_ZNSi*" "_ZNKSi*" "_ZNSo*" "_ZNKSo*" "_ZNSd*" "_ZNKSd*"
    "_ZTISa*" "_ZTISb*" "_ZTISs*" "_ZTISi*" "_ZTISo*" "_ZTISd*" "_ZTSSa*" "_ZTSSb*" "_ZTSSs*" "_ZTSSi*" "_ZTSSo*" "_ZTSSd*"
    "_ZTVSa*" "_ZTVSb*" "_ZTVSs*" "_ZTVSi*" "_ZTVSo*" "_ZTVSd*" "_ZTTSi*" "_ZTTSo*" "_ZTTSd*"
    "_ZThn*St*" "_ZTv*St*" "_ZTch*St*" "_ZTh*_NS[abdios]*" "_ZTv*_NS[abdios]*" "_ZTc*_NS[abdios]*"
    "_ZN9__gnu_cxx*" "_ZNK9__gnu_cxx*" "_ZTIN9__gnu_cxx*" "_ZTSN9__gnu_cxx*" "_ZTVN9__gnu_cxx*" "_ZGVZN9__gnu_cxx*"
    "_ZN10__cxxabiv1*" "_ZNK10__cxxabiv1*" "_ZTIN10__cxxabiv1*" "_ZTSN10__cxxabiv1*" "_ZTVN10__cxxabiv1*"
    "_ZTI?" "_ZTS?" "_ZTIP?" "_ZTSP?" "_ZTIPK?" "_ZTSPK?" "_ZTID?" "_ZTSD?" "_ZTIPD?" "_ZTSPD?" "_ZTIPKD?" "_ZTSPKD?"
    "_ZZNSt*" "_ZZNKSt*" "__cxa_*" "__gxx_personality*" "__dynamic_cast" "_Znw*" "_Zna*" "_Zdl*" "_Zda*")
if(CPPTIFF_PRIVATE_RUNTIME AND UNIX AND NOT APPLE)
    string(REPLACE ";" ";\n    " CPPTIFF_RUNTIME_LOCAL "${CPPTIFF_RUNTIME_SYMBOLS}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cpptiff_private_runtime.map" "{\n  local:\n    ${CPPTIFF_RUNTIME_LOCAL};\n};\n")
    target_link_options(cppTiff_shared PRIVATE "LINKER:--exclude-libs,libstdc++.a:libsupc++.a:libgcc.a:libgcc_eh.a"
                                               "LINKER:--version-script,${CMAKE_CURRENT_BINARY_DIR}/cpptiff_private_runtime.map")
elseif(CPPTIFF_PRIVATE_RUNTIME AND APPLE)
    # (Mach-O names start with one more _)
    list(TRANSFORM CPPTIFF_RUNTIME_SYMBOLS PREPEND "_" OUTPUT_VARIABLE CPPTIFF_RUNTIME_MACHO)
    string(REPLACE ";" "\n" CPPTIFF_RUNTIME_TEXT "${CPPTIFF_RUNTIME_MACHO}")
    file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/cpptiff_private_runtime.txt" "${CPPTIFF_RUNTIME_TEXT}\n")
    target_link_options(cppTiff_shared PRIVATE "LINKER:-unexported_symbols_list,${CMAKE_CURRENT_BINARY_DIR}/cpptiff_private_runtime.txt")
endif()

# CPPTIFF_WINDOWS_EXPORTS (Windows with MinGW, on by default): the DLL exports cpp-tiff's own functions and libtiff's
# API as libtiff.def lists it (175 of its 197 names with libtiff 4.7.1, those the library links), and nothing else:
# apart from TIFFOpenW and TIFFOpenWExt, which only Windows has, a subset of what the Linux and macOS libraries export,
# which also export about 100 other libtiff names (TIFFFillStrip, _TIFFGetOffsetFromDirNumber, the codecs' TIFFInit
# functions, LogL16toY, uv_decode and the fax tables among them: 102 with libtiff 4.7.1). MinGW's linker exports every
# global name of a DLL in which none is marked for export (1.9.0's DLL exported 938: the GPU internals, the C++ runtime's templates, libgcc's
# unwinder and thread-local storage, libtiff's internals and the bundled zstd, libdeflate and zlib among them), and
# only the marked ones once some are. cpp-tiff's functions are marked where they are defined (CPPTIFF_API,
# src/apiexport.h). libtiff's are listed for the linker in a module-definition file written here: the names of
# libtiff's own list for its Windows DLL (libtiff/libtiff.def), without the functions of the parts of libtiff that
# the library does not link (CPPTIFF_LIBTIFF_NOT_LINKED: its RGBA image reader, color conversions, directory
# printing, client info, tag extensions and version text; the Linux and macOS libraries hold none of them either).
# The file is the last thing on the link line, after libtiff.a: there it only exports names the link already
# holds, so that the DLL's code is the code it was, where a name listed before the archives is looked up in them
# (the whole of libtiff's list would link those parts in, and move the rest). A listed function that the link
# does not hold fails it ("cannot export <name>: symbol not defined"): add the name to CPPTIFF_LIBTIFF_NOT_LINKED
# (another libtiff version may bring one). --exclude-all-symbols keeps the linker from exporting everything again,
# should the marks and the list both be gone. With explicit exports, the linker's --exclude-libs changes nothing
# (it limits only what the linker exports by itself). Off, the DLL exports every global name, as up to 1.9.0, or
# what the linker options of a build that includes this one say.
option(CPPTIFF_WINDOWS_EXPORTS "Windows (MinGW): the DLL exports only cpp-tiff's functions and the libtiff API" ON)
# (the linker options and the module-definition file below are GNU ld's: MinGW only)
if(WIN32 AND MINGW AND CPPTIFF_WINDOWS_EXPORTS)
    set(CPPTIFF_LIBTIFF_NOT_LINKED
        TIFFAccessTagMethods TIFFCIELabToRGBInit TIFFCIELabToXYZ TIFFGetClientInfo TIFFGetTagListCount
        TIFFGetTagListEntry TIFFGetVersion TIFFPrintDirectory TIFFReadRGBAImage TIFFReadRGBAImageOriented
        TIFFReadRGBAStrip TIFFReadRGBAStripExt TIFFReadRGBATile TIFFReadRGBATileExt TIFFRGBAImageBegin
        TIFFRGBAImageEnd TIFFRGBAImageGet TIFFRGBAImageOK TIFFSetClientInfo TIFFXYZToRGB TIFFYCbCrtoRGB
        TIFFYCbCrToRGBInit)
    # (libtiff.def is "EXPORTS" and one name a line: each line, ';' comments and the EXPORTS keyword taken off, is a
    # libtiff name. A line with more after its name, such as @ordinal, DATA or =internal, is not a list of names
    # this reads: it fails the configure, rather than the DLL exporting something else than libtiff's list says)
    # (the comments taken off the file's text first: a ';' in a line would split it as a CMake list)
    file(READ "${LIBTIFF_DIR}/libtiff/libtiff.def" CPPTIFF_LIBTIFF_DEF)
    string(REGEX REPLACE ";[^\n]*" "" CPPTIFF_LIBTIFF_DEF "${CPPTIFF_LIBTIFF_DEF}")
    string(REPLACE "\n" ";" CPPTIFF_LIBTIFF_DEF_LINES "${CPPTIFF_LIBTIFF_DEF}")
    set(CPPTIFF_LIBTIFF_API)
    foreach(CPPTIFF_LINE IN LISTS CPPTIFF_LIBTIFF_DEF_LINES)
        string(STRIP "${CPPTIFF_LINE}" CPPTIFF_LINE)
        # (the EXPORTS keyword before the first name, on its line; a LIBRARY line names the DLL)
        string(REGEX REPLACE "^EXPORTS([ \t]+|$)" "" CPPTIFF_LINE "${CPPTIFF_LINE}")
        if(CPPTIFF_LINE STREQUAL "" OR CPPTIFF_LINE MATCHES "^LIBRARY([ \t]|$)")
            continue()
        endif()
        if(NOT CPPTIFF_LINE MATCHES "^_?TIFF[A-Za-z0-9_]*$")
            message(FATAL_ERROR "${LIBTIFF_DIR}/libtiff/libtiff.def has a line this does not read: \"${CPPTIFF_LINE}\" "
                                "(one libtiff name a line expected)")
        endif()
        list(APPEND CPPTIFF_LIBTIFF_API "${CPPTIFF_LINE}")
    endforeach()
    list(REMOVE_ITEM CPPTIFF_LIBTIFF_API ${CPPTIFF_LIBTIFF_NOT_LINKED})
    list(REMOVE_DUPLICATES CPPTIFF_LIBTIFF_API)
    list(LENGTH CPPTIFF_LIBTIFF_API CPPTIFF_LIBTIFF_API_COUNT)
    if(CPPTIFF_LIBTIFF_API_COUNT LESS 150 OR NOT "TIFFOpen" IN_LIST CPPTIFF_LIBTIFF_API)
        message(FATAL_ERROR "${LIBTIFF_DIR}/libtiff/libtiff.def names ${CPPTIFF_LIBTIFF_API_COUNT} functions of "
                            "libtiff's API to export (175 with libtiff 4.7.1): it is not the list it was")
    endif()
    string(REPLACE ";" "\n    " CPPTIFF_LIBTIFF_EXPORTS "${CPPTIFF_LIBTIFF_API}")
    # (written when it changes only: the link depends on it)
    file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/cpptiff_exports.def"
         CONTENT "EXPORTS\n    ${CPPTIFF_LIBTIFF_EXPORTS}\n")
    target_compile_definitions(cppTiff_shared PRIVATE CPPTIFF_DLL_EXPORTS)
    target_link_options(cppTiff_shared PRIVATE "LINKER:--exclude-all-symbols")
    # (after the target's other link libraries, which are given above)
    target_link_libraries(cppTiff_shared PRIVATE "${CMAKE_CURRENT_BINARY_DIR}/cpptiff_exports.def")
endif()

install(TARGETS cppTiff_shared
        PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE GROUP_READ GROUP_WRITE GROUP_EXECUTE WORLD_READ WORLD_WRITE WORLD_EXECUTE
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)

# Optional benchmark executables for comparing reader/writer versions (not installed).
# Enable with -DBUILD_BENCH=ON. See benchmarks/run_bench.sh.
option(BUILD_BENCH "Build the read/write benchmark executables" OFF)
if(BUILD_BENCH)
    add_executable(benchRead ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/benchread.cpp)
    set_target_properties(benchRead PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(benchRead PRIVATE ${SRC_DIR})
    target_link_libraries(benchRead PRIVATE cppTiff_shared OpenMP::OpenMP_CXX)

    add_executable(benchWrite ${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/benchwrite.cpp)
    set_target_properties(benchWrite PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(benchWrite PRIVATE ${SRC_DIR})
    target_link_libraries(benchWrite PRIVATE cppTiff_shared OpenMP::OpenMP_CXX)
endif()

# Round-trip smoke tests: write small random data, read it back, verify.
# Enable with -DBUILD_TESTS=ON, then run `ctest` in the build dir.
option(BUILD_TESTS "Build and register the round-trip smoke tests" OFF)
if(BUILD_TESTS)
    enable_testing()
    add_executable(roundtripTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/roundtrip.cpp)
    set_target_properties(roundtripTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    # libtiff's headers: the tests write fixtures the library cannot, such as
    # planar color, with the libtiff built into it.
    target_include_directories(roundtripTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
    target_link_libraries(roundtripTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX)
    add_test(NAME roundtrip COMMAND roundtripTest ${CMAKE_CURRENT_BINARY_DIR})
    # A stack counted while it grows (tests/growing.cpp), on Linux once more with the memory map that the library counts with on
    # Windows and macOS: with a copy of src/helperfunctions.cpp built so
    add_executable(growingTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/growing.cpp)
    set(GROWING_TESTS growing)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(growing_mapTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/growing.cpp ${SRC_DIR}/helperfunctions.cpp ${SRC_DIR}/pathutil.cpp)
        target_compile_definitions(growing_mapTest PRIVATE CPPTIFF_TEST_WITH_MAP)
        list(APPEND GROWING_TESTS growing_map)
    endif()
    find_package(Threads REQUIRED)
    foreach(name IN LISTS GROWING_TESTS)
        set_target_properties(${name}Test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(${name}Test PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(${name}Test PRIVATE cppTiff_shared OpenMP::OpenMP_CXX Threads::Threads)
        add_test(NAME ${name} COMMAND ${name}Test ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(${name} PROPERTIES TIMEOUT 120)
    endforeach()
    # GPU reads against the CPU reader (skipped without an NVIDIA GPU and driver; without nvCOMP, zstd and deflate are
    # decoded on the host); the tests load the driver
    # with a copy of their own of src/gpu/cudaapi.cpp, since the library exports nothing of its GPU internals
    add_executable(gpuTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gputest.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
    set_target_properties(gpuTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
    # (and zstd, for frames with content checksums, which libtiff does not write)
    target_link_libraries(gpuTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} libzstd_static)
    add_test(NAME gpu COMMAND gpuTest ${CMAKE_CURRENT_BINARY_DIR})
    # GPU reads and writes beside CUDA graph captures, in a process of their own (tests/gputest.cpp's captureChecks;
    # skipped without an NVIDIA GPU and driver)
    add_test(NAME gpucapture COMMAND gpuTest ${CMAKE_CURRENT_BINARY_DIR} capture)
    add_executable(gpuWriteTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuwritetest.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
    set_target_properties(gpuWriteTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuWriteTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
    target_link_libraries(gpuWriteTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
    add_test(NAME gpuwrite COMMAND gpuWriteTest ${CMAKE_CURRENT_BINARY_DIR})
    # The bookkeeping of slots set aside after a GPU timeout (tests/gpuslots.cpp: src/gpu/gpucommon.cpp built in, with a
    # stand-in driver table; needs no GPU)
    add_executable(gpuSlotTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuslots.cpp ${SRC_DIR}/gpu/gpucommon.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
    set_target_properties(gpuSlotTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuSlotTest PRIVATE ${SRC_DIR})
    target_link_libraries(gpuSlotTest PRIVATE OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
    add_test(NAME gpuslots COMMAND gpuSlotTest)
    set_tests_properties(gpuslots PROPERTIES RUN_SERIAL TRUE)   # (it checks that waits end within half a second)
    # (the kernels that check nvCOMP's output, compiled for the CPU)
    add_executable(gpuKernelsTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpukernels.cpp)
    set_target_properties(gpuKernelsTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    target_include_directories(gpuKernelsTest PRIVATE ${SRC_DIR})
    add_test(NAME gpukernels COMMAND gpuKernelsTest)
    # GPU reads and writes given GPU memory lent for their buffers (GpuTiffScratch: tests/gpulendtest.cpp; Linux with an
    # NVIDIA GPU, skipped elsewhere): the values, what they needed and used, the device's free memory, the slots' buffers
    # left as they were, blocks refused, a timeout, nvCOMP's start beside a block, and warm lent calls making no
    # allocation, free or free-memory call of the driver (counted by the test's own ioctl, which the executable exports,
    # as tests/gpuwarm.cpp counts them)
    add_executable(gpuLendTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulendtest.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
    set_target_properties(gpuLendTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set_target_properties(gpuLendTest PROPERTIES ENABLE_EXPORTS ON)
    endif()
    target_include_directories(gpuLendTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
    target_link_libraries(gpuLendTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpulend)
    add_test(NAME gpulend COMMAND gpuLendTest ${CMAKE_CURRENT_BINARY_DIR}/gpulend)
    set_tests_properties(gpulend PROPERTIES RUN_SERIAL TRUE)
    # Linux and macOS: a program that loaded the library and unloaded it again forks cleanly, three times over
    # (tests/forkunload.cpp): the handlers the library runs around fork() (src/forksafety.h) go with it
    if(NOT WIN32)
        add_executable(forkUnloadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/forkunload.cpp)
        target_link_libraries(forkUnloadTest PRIVATE ${CMAKE_DL_LIBS})
        add_dependencies(forkUnloadTest cppTiff_shared)
        add_test(NAME forkunload COMMAND forkUnloadTest $<TARGET_FILE:cppTiff_shared>)
        # programs that end while other threads read and write (not Windows: there exit() ends those threads first)
        add_executable(exitBesideTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/exitbeside.cpp)
        set_target_properties(exitBesideTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(exitBesideTest PRIVATE ${SRC_DIR})
        target_link_libraries(exitBesideTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX)
        add_test(NAME exitbeside COMMAND exitBesideTest ${CMAKE_CURRENT_BINARY_DIR})
        set_tests_properties(exitbeside PROPERTIES TIMEOUT 300)
    endif()
    # Linux: ordinary calls throw no exception (tests/nothrow.cpp), and a child forked during a process's first read or write
    # makes its own (tests/firstfork.cpp); a file cut and written again meanwhile ends no process that reads it, and has none
    # write past its buffers (tests/rewritten.cpp). ENABLE_EXPORTS: the first two's functions stand in for libgcc's and the C library's
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        foreach(t noThrow firstFork rewritten)
            string(TOLOWER ${t} name)
            add_executable(${t}Test ${CMAKE_CURRENT_SOURCE_DIR}/tests/${name}.cpp)
            set_target_properties(${t}Test PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
            target_include_directories(${t}Test PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
            target_link_libraries(${t}Test PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
            add_test(NAME ${name} COMMAND ${t}Test ${CMAKE_CURRENT_BINARY_DIR})
            set_tests_properties(${name} PROPERTIES TIMEOUT 300)
        endforeach()
        set_tests_properties(rewritten PROPERTIES TIMEOUT 400)   # (17 kinds of call of 20 s at most)
    endif()
    # Linux: GPU reads and writes in a child made by fork() (tests/gpufork.cpp): after a parent that never used CUDA
    # they work, after one that did they fail and say why (both skipped without a GPU), and in a child that can start
    # no thread the calls of several threads fail rather than throw
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        add_executable(gpuForkTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpufork.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
        set_target_properties(gpuForkTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuForkTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuForkTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        foreach(m clean cudaparent nothreads failedparent)
            file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpufork_${m})
            add_test(NAME gpufork_${m} COMMAND gpuForkTest ${CMAKE_CURRENT_BINARY_DIR}/gpufork_${m} ${m})
        endforeach()
        # How GPU reads find nvCOMP (tests/nvcompload.cpp): a candidate of a version cpp-tiff refuses (a library that
        # calls itself nvCOMP 4.0.0, tests/fakenvcomp.cpp) is closed and the next one tried, and without nvCOMP a GPU
        # read of zstd strips says once that they are decoded on the CPU (skipped without a GPU)
        add_library(fakeNvcomp4 SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakenvcomp.cpp)
        add_executable(nvcompLoadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/nvcompload.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
        set_target_properties(nvcompLoadTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(nvcompLoadTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(nvcompLoadTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(nvcompLoadTest fakeNvcomp4)
        # GPU reads behind work set aside after a timeout (tests/gpulosttest.cpp: buffers grown, gpuReleaseTiffBuffers
        # from another thread, a second context; skipped without a GPU)
        add_executable(gpuLostTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulosttest.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
        set_target_properties(gpuLostTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuLostTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuLostTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpulost)
        add_test(NAME gpulost COMMAND gpuLostTest ${CMAKE_CURRENT_BINARY_DIR}/gpulost)
        # GPU reads and writes whose kept buffers are big enough ask the driver for no free memory, and calls that
        # allocate size their parts as 1.9.1 did (tests/gpuwarm.cpp: the driver's control calls counted by the test's own
        # ioctl, which the executable exports, and by the library's profile line; skipped without a GPU); keep0: a read
        # decoded on the host under CPPTIFF_GPU_KEEP_MB=0 pins its staging anew each call, and asks nothing for that
        add_executable(gpuWarmTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuwarm.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
        set_target_properties(gpuWarmTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON ENABLE_EXPORTS ON)
        target_include_directories(gpuWarmTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuWarmTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuwarm)
        add_test(NAME gpuwarm COMMAND gpuWarmTest ${CMAKE_CURRENT_BINARY_DIR}/gpuwarm)
        add_test(NAME gpuwarm_keep0 COMMAND gpuWarmTest ${CMAKE_CURRENT_BINARY_DIR}/gpuwarm keep0)
        set_tests_properties(gpuwarm_keep0 PROPERTIES ENVIRONMENT "CPPTIFF_GPU_KEEP_MB=0;CPPTIFF_NVCOMP=0;CPPTIFF_GPU_STRICT=0")
        # GPU reads and writes with too little free GPU memory (tests/gpumem.cpp: the device filled by the test's own
        # allocations): they make room and go on in smaller parts, or fail with their sizes; skipped without a GPU
        add_executable(gpuMemTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpumem.cpp ${SRC_DIR}/gpu/cudaapi.cpp)
        set_target_properties(gpuMemTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuMemTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuMemTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpumem)
        add_test(NAME gpumem COMMAND gpuMemTest ${CMAKE_CURRENT_BINARY_DIR}/gpumem)
        add_test(NAME gpumem_host COMMAND gpuMemTest ${CMAKE_CURRENT_BINARY_DIR}/gpumem host)
        set_tests_properties(gpumem_host PROPERTIES ENVIRONMENT "CPPTIFF_NVCOMP=0;CPPTIFF_GPU_LZW=0;CPPTIFF_GPU_KEEP_MB=64;CPPTIFF_GPU_STRICT=0")
        set_tests_properties(gpuwarm gpuwarm_keep0 gpumem gpumem_host PROPERTIES RUN_SERIAL TRUE)
        # GPU reads short of GPU memory, without a GPU: tests/fakecuda.cpp stands in for the driver (device memory is host memory with a
        # limit, and the kernels of the reads run on the CPU) and tests/fakenvcomp6.cpp for nvCOMP, both found by the tests'
        # environment: reads lent some memory (tests/gpuidle.cpp), reads as it runs out, down to none (tests/gpushort.cpp), the
        # parts that such a read makes and when it borrows (tests/gpuparts.cpp), what the library holds after calls that
        # borrow and calls that do not (tests/gpuheld.cpp), and that the program's work queued before a call comes first
        # (tests/gpuorder.cpp)
        add_library(fakeCuda SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakecuda.cpp)
        set_target_properties(fakeCuda PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OUTPUT_NAME cuda SOVERSION 1
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakecuda)
        # (and once more, as a driver that has the virtual memory calls, for tests/gpuroomread.cpp)
        add_library(fakeCudaRoom SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakecuda.cpp)
        target_compile_definitions(fakeCudaRoom PRIVATE FAKE_ROOM)
        set_target_properties(fakeCudaRoom PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OUTPUT_NAME cuda SOVERSION 1
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakecudaroom)
        add_library(fakeNvcomp6 SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakenvcomp6.cpp)
        set_target_properties(fakeNvcomp6 PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakecuda)
        target_link_libraries(fakeNvcomp6 PRIVATE libzstd_static libdeflate_static fakeCuda)
        target_include_directories(fakeNvcomp6 PRIVATE ${SRC_DIR})
        add_executable(gpuIdleTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuidle.cpp)
        set_target_properties(gpuIdleTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuIdleTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuIdleTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuIdleTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuidle)
        add_test(NAME gpuidle COMMAND gpuIdleTest ${CMAKE_CURRENT_BINARY_DIR}/gpuidle)
        set_tests_properties(gpuidle PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        add_executable(gpuShortTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpushort.cpp)
        set_target_properties(gpuShortTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuShortTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuShortTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuShortTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpushort)
        add_test(NAME gpushort COMMAND gpuShortTest ${CMAKE_CURRENT_BINARY_DIR}/gpushort)
        set_tests_properties(gpushort PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (and with less pinned memory kept than the strips of its file need)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpushort_keep)
        add_test(NAME gpushort_keep COMMAND gpuShortTest ${CMAKE_CURRENT_BINARY_DIR}/gpushort_keep keep)
        set_tests_properties(gpushort_keep PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2;CPPTIFF_GPU_KEEP_MB=128")
        # (and with a time limit of 1 s: with the machine to itself)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpushort_clock)
        add_test(NAME gpushort_clock COMMAND gpuShortTest ${CMAKE_CURRENT_BINARY_DIR}/gpushort_clock clock)
        set_tests_properties(gpushort_clock PROPERTIES RUN_SERIAL TRUE ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        add_executable(gpuOrderTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuorder.cpp)
        set_target_properties(gpuOrderTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuOrderTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuOrderTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuOrderTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuorder)
        add_test(NAME gpuorder COMMAND gpuOrderTest ${CMAKE_CURRENT_BINARY_DIR}/gpuorder)
        # (it waits 60 ms for work that must not come: on a busy machine that could come later and be missed)
        set_tests_properties(gpuorder PROPERTIES RUN_SERIAL TRUE ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        add_executable(gpuPartsTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuparts.cpp)
        set_target_properties(gpuPartsTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuPartsTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuPartsTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuPartsTest fakeCuda fakeNvcomp6)
        # (in entries of about 3 minutes each, for ctest -j: as many as Entry in tests/gpuparts.cpp has, else each fails. All in one, 15 to 19 minutes:
        # gpuPartsTest <folder>)
        set(GPUPARTS_ENTRIES 5)
        math(EXPR last "${GPUPARTS_ENTRIES} - 1")
        foreach(k RANGE ${last})
            file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_${k})
            add_test(NAME gpuparts_${k} COMMAND gpuPartsTest ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_${k} part ${k} ${GPUPARTS_ENTRIES})
            set_tests_properties(gpuparts_${k} PROPERTIES ENVIRONMENT
                "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        endforeach()
        # (it takes up to 4 GB: fewer beside it, for margin on a machine of 16 GB; the tests took at most 9 GB with ctest -j 4 without this)
        set_tests_properties(gpuparts_4 PROPERTIES PROCESSORS 2)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuparts0)
        add_test(NAME gpuparts_keep0 COMMAND gpuPartsTest ${CMAKE_CURRENT_BINARY_DIR}/gpuparts0 keep0)
        set_tests_properties(gpuparts_keep0 PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2;CPPTIFF_GPU_KEEP_MB=0")
        # (reads in halves that change to pinned memory in the middle)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_forms)
        add_test(NAME gpuparts_forms COMMAND gpuPartsTest ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_forms forms)
        set_tests_properties(gpuparts_forms PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (which zstd reads go in two halves, by the compute capability that the stand-in says)
        foreach(cc 0 70 80 89 100 120)
            file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_cc${cc})
            add_test(NAME gpuparts_cc${cc} COMMAND gpuPartsTest ${CMAKE_CURRENT_BINARY_DIR}/gpuparts_cc${cc} bycard)
            set_tests_properties(gpuparts_cc${cc} PROPERTIES ENVIRONMENT
                "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2;FAKE_CC=${cc}")
        endforeach()
        add_executable(gpuListTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulist.cpp)
        set_target_properties(gpuListTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuListTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuListTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuListTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpulist)
        add_test(NAME gpulist COMMAND gpuListTest ${CMAKE_CURRENT_BINARY_DIR}/gpulist)
        set_tests_properties(gpulist PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (nvCOMP's output is checked before it is used)
        add_executable(gpuChecksTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuchecks.cpp)
        set_target_properties(gpuChecksTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuChecksTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuChecksTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuChecksTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuchecks)
        add_test(NAME gpuchecks COMMAND gpuChecksTest ${CMAKE_CURRENT_BINARY_DIR}/gpuchecks)
        set_tests_properties(gpuchecks PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (a slice's last strip, stored with its rows or with all the rows of the others)
        add_executable(gpuStripsTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpustrips.cpp)
        set_target_properties(gpuStripsTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuStripsTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuStripsTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuStripsTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpustrips)
        add_test(NAME gpustrips COMMAND gpuStripsTest ${CMAKE_CURRENT_BINARY_DIR}/gpustrips)
        set_tests_properties(gpustrips PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (with a pinned buffer kept that is smaller than a part's strips: a read whose short last strips the host decodes stages as one of a file without them)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpustrips_keep128)
        add_test(NAME gpustrips_keep128 COMMAND gpuStripsTest ${CMAKE_CURRENT_BINARY_DIR}/gpustrips_keep128)
        set_tests_properties(gpustrips_keep128 PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;CPPTIFF_GPU_KEEP_MB=128;OMP_NUM_THREADS=2")
        # (reads short of GPU memory planned by the counted work memory of zstd strips: beside the stand-in with a build id that src/gpu/zstdwork.h has)
        add_library(fakeNvcomp61 SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakenvcomp6.cpp)
        set_target_properties(fakeNvcomp61 PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakecuda)
        target_include_directories(fakeNvcomp61 PRIVATE ${SRC_DIR})
        target_link_libraries(fakeNvcomp61 PRIVATE libzstd_static libdeflate_static fakeCuda "-Wl,--build-id=0x40581269dad28d47f0f0f0f0f0f0f0f0f0f0f0f0")
        add_executable(gpuCountTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpucount.cpp)
        set_target_properties(gpuCountTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuCountTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuCountTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS} libzstd_static)
        add_dependencies(gpuCountTest fakeCuda fakeNvcomp61)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpucount)
        add_test(NAME gpucount COMMAND gpuCountTest ${CMAKE_CURRENT_BINARY_DIR}/gpucount)
        set_tests_properties(gpucount PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp61>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (room around the buffer that zstd strips are decoded to, see gpuroom.h: which strips are then followed, and that such a buffer goes only once its work has ended)
        add_executable(gpuRoomReadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuroomread.cpp)
        set_target_properties(gpuRoomReadTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuRoomReadTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuRoomReadTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuRoomReadTest fakeCudaRoom fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuroomread)
        add_test(NAME gpuroomread COMMAND gpuRoomReadTest ${CMAKE_CURRENT_BINARY_DIR}/gpuroomread)
        set_tests_properties(gpuroomread PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecudaroom;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (gpuroom.h alone, on a stand-in of its own. GPUROOM_TEST_ROUNDS: rounds of each thread)
        add_executable(gpuRoomTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuroomtest.cpp)
        set_target_properties(gpuRoomTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuRoomTest PRIVATE ${SRC_DIR}/gpu)
        target_link_libraries(gpuRoomTest PRIVATE ${CMAKE_DL_LIBS} OpenMP::OpenMP_CXX)
        add_test(NAME gpuroom COMMAND gpuRoomTest)
        set_tests_properties(gpuroom PROPERTIES ENVIRONMENT "GPUROOM_TEST_ROUNDS=20")
        # (what a read says once a CUDA error has ended the context)
        add_executable(gpuEndedTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuended.cpp)
        set_target_properties(gpuEndedTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuEndedTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuEndedTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuEndedTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuended)
        add_test(NAME gpuended COMMAND gpuEndedTest ${CMAKE_CURRENT_BINARY_DIR}/gpuended)
        set_tests_properties(gpuended PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        add_executable(gpuHeldTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuheld.cpp)
        set_target_properties(gpuHeldTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuHeldTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuHeldTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuHeldTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuheld)
        add_test(NAME gpuheld COMMAND gpuHeldTest ${CMAKE_CURRENT_BINARY_DIR}/gpuheld)
        set_tests_properties(gpuheld PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (with pinned memory refused)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuheld_refused)
        add_test(NAME gpuheld_refused COMMAND gpuHeldTest ${CMAKE_CURRENT_BINARY_DIR}/gpuheld_refused refused)
        set_tests_properties(gpuheld_refused PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (and with less pinned memory kept than a big strip's buffers have)
        foreach(keep 0 128)
            file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuheld_keep${keep})
            add_test(NAME gpuheld_keep${keep} COMMAND gpuHeldTest ${CMAKE_CURRENT_BINARY_DIR}/gpuheld_keep${keep} 500000 12)
            set_tests_properties(gpuheld_keep${keep} PROPERTIES ENVIRONMENT
                "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2;CPPTIFF_GPU_KEEP_MB=${keep}")
        endforeach()
        # With the library's switch for borrowing as it is shipped a read borrows nothing, and goes in every step as one of a
        # caller that says nothing of borrowing (tests/gpunever.cpp): with the stand-ins, and on a GPU (skipped without one)
        add_executable(gpuNeverTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpunever.cpp)
        set_target_properties(gpuNeverTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuNeverTest PRIVATE ${SRC_DIR})
        target_link_libraries(gpuNeverTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuNeverTest fakeCuda fakeNvcomp6)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpunever ${CMAKE_CURRENT_BINARY_DIR}/gpunever_card)
        # (standins: it fails, and is not skipped, where the stand-ins do not load)
        add_test(NAME gpunever COMMAND gpuNeverTest ${CMAKE_CURRENT_BINARY_DIR}/gpunever standins)
        set_tests_properties(gpunever PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp6>;OMP_NUM_THREADS=2")
        add_test(NAME gpunever_card COMMAND gpuNeverTest ${CMAKE_CURRENT_BINARY_DIR}/gpunever_card)
        # (where the driver's memory differs from run to run, programs are run again: 1,278 s on an A100, near ctest's 1,500)
        set_tests_properties(gpunever_card PROPERTIES RUN_SERIAL TRUE TIMEOUT 3600)
        # (a read that may ask its caller's allocator for memory)
        add_executable(gpuAskTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpuask.cpp)
        set_target_properties(gpuAskTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuAskTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_compile_definitions(gpuAskTest PRIVATE GPUASK_SOURCES="${SRC_DIR}")
        target_link_libraries(gpuAskTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuAskTest fakeCuda fakeNvcomp61)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpuask)
        add_test(NAME gpuask COMMAND gpuAskTest ${CMAKE_CURRENT_BINARY_DIR}/gpuask)
        set_tests_properties(gpuask PROPERTIES ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecuda;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp61>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (its group "waits" measures times)
        set_tests_properties(gpuask PROPERTIES RUN_SERIAL TRUE)
        # (nvCOMP started as a read ends, so that later reads can borrow: beside a stand-in that has what the library asks a driver for around such a start)
        add_library(fakeCudaStart SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/fakecuda.cpp)
        set_target_properties(fakeCudaStart PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON OUTPUT_NAME cuda SOVERSION 1
            LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/fakecudastart)
        target_compile_definitions(fakeCudaStart PRIVATE FAKE_START)
        add_executable(gpuLateTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/gpulate.cpp)
        set_target_properties(gpuLateTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(gpuLateTest PRIVATE ${SRC_DIR} ${LIBTIFF_DIR}/libtiff)
        target_link_libraries(gpuLateTest PRIVATE cppTiff_shared OpenMP::OpenMP_CXX ${CMAKE_DL_LIBS})
        add_dependencies(gpuLateTest fakeCudaStart fakeNvcomp61)
        file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/gpulate)
        # (its groups that go by a few ms of the clock have the machine to themselves; the two others take 10 minutes)
        add_test(NAME gpulate COMMAND gpuLateTest ${CMAKE_CURRENT_BINARY_DIR}/gpulate mark0 mark1)
        add_test(NAME gpulate_times COMMAND gpuLateTest ${CMAKE_CURRENT_BINARY_DIR}/gpulate when looks behind early never room others says)
        set_tests_properties(gpulate_times PROPERTIES RUN_SERIAL TRUE)
        set_tests_properties(gpulate gpulate_times PROPERTIES TIMEOUT 2700 ENVIRONMENT
            "LD_LIBRARY_PATH=${CMAKE_CURRENT_BINARY_DIR}/fakecudastart;CPPTIFF_NVCOMP_LIBRARY=$<TARGET_FILE:fakeNvcomp61>;CPPTIFF_GPU_STRICT=0;OMP_NUM_THREADS=2")
        # (which cards its forecast knows)
        add_executable(forecastClockTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/forecastclock.cpp)
        set_target_properties(forecastClockTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(forecastClockTest PRIVATE ${SRC_DIR})
        add_test(NAME forecastclock COMMAND forecastClockTest)
        # (its answers, whatever the constants)
        add_executable(forecastAnswersTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/forecastanswers.cpp)
        set_target_properties(forecastAnswersTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(forecastAnswersTest PRIVATE ${SRC_DIR}/gpu)
        add_test(NAME forecastanswers COMMAND forecastAnswersTest)
        # (and what it does with loans that waited, and with what the reviews of its version 10 found)
        add_executable(forecastLoansTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/forecastloans.cpp)
        set_target_properties(forecastLoansTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(forecastLoansTest PRIVATE ${SRC_DIR}/gpu)
        add_test(NAME forecastloans COMMAND forecastLoansTest)
        # The thread on which a read will ask its caller for memory (src/gpu/lender_form.h, one file with cpp-zarr's)
        find_package(Threads REQUIRED)
        add_executable(lenderFormTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/lenderform.cpp ${CMAKE_CURRENT_SOURCE_DIR}/tests/headermacros.cpp)
        set_target_properties(lenderFormTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(lenderFormTest PRIVATE ${SRC_DIR})
        target_link_libraries(lenderFormTest PRIVATE Threads::Threads)
        add_test(NAME lenderform COMMAND lenderFormTest)
        # Whether a loop of reads gets shorter by what it borrows beside other Python threads (python/steptimes.h, one file with cpp-zarr's): by arithmetic, no Python
        add_executable(stepTimesTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/steptimes.cpp)
        set_target_properties(stepTimesTest PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON)
        target_include_directories(stepTimesTest PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/python)
        add_test(NAME steptimes COMMAND stepTimesTest)
        foreach(m refused fallback note off device)
            add_test(NAME nvcomp_${m} COMMAND nvcompLoadTest ${m} $<TARGET_FILE:fakeNvcomp4> ${CMAKE_CURRENT_BINARY_DIR})
        endforeach()
        # (these three write the same files: one at a time)
        set_tests_properties(nvcomp_note nvcomp_off nvcomp_device PROPERTIES RESOURCE_LOCK nvcomp_files)
    endif()
    # Windows: a thread that wrote and read through a DLL that loads the library, as MATLAB calls a mex file, exits
    # cleanly after that DLL is unloaded, three times over, with the library and libgomp kept loaded each time
    # (tests/winunload/unloadtest.cpp); built with the release's GCC 12.2, it crashed before src/winruntime.cpp
    if(WIN32)
        add_library(fakemex SHARED ${CMAKE_CURRENT_SOURCE_DIR}/tests/winunload/fakemex.cpp)
        set_target_properties(fakemex PROPERTIES PREFIX "")
        target_include_directories(fakemex PRIVATE ${SRC_DIR})
        # Linked as build_mex.m links the mex files: their own C++ runtime and threads library inside them, and
        # libgcc_eh.a before the library, which exported its static libgcc's unwinder too up to 1.9.0 (and does
        # with CPPTIFF_WINDOWS_EXPORTS off)
        execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-file-name=libgcc_eh.a
                        OUTPUT_VARIABLE CPPTIFF_GCC_EH OUTPUT_STRIP_TRAILING_WHITESPACE)
        file(TO_CMAKE_PATH "${CPPTIFF_GCC_EH}" CPPTIFF_GCC_EH)
        if(NOT IS_ABSOLUTE "${CPPTIFF_GCC_EH}" OR NOT EXISTS "${CPPTIFF_GCC_EH}")
            set(CPPTIFF_GCC_EH "")
        endif()
        target_link_libraries(fakemex PRIVATE ${CPPTIFF_GCC_EH} cppTiff_shared -static)
        add_executable(unloadTest ${CMAKE_CURRENT_SOURCE_DIR}/tests/winunload/unloadtest.cpp)
        target_link_libraries(unloadTest PRIVATE -static)
        add_dependencies(unloadTest fakemex)
        add_test(NAME unload COMMAND unloadTest ${CMAKE_CURRENT_BINARY_DIR}/unloadTest.tif 1 3 1 check)
    endif()
    # A test that finds nothing here to run on (no GPU, say) ends with 77, and ctest then says "Skipped" in place of "Passed"
    get_property(cpptiff_tests DIRECTORY PROPERTY TESTS)
    set_tests_properties(${cpptiff_tests} PROPERTIES SKIP_RETURN_CODE 77)
    # Those that need a GPU: ctest -L card. The others that are named gpu* run with stand-ins for the driver and nvCOMP
    foreach(t gpu gpucapture gpuwrite gpulend gpulost gpumem gpumem_host gpunever_card gpuwarm gpuwarm_keep0 gpufork_clean gpufork_cudaparent
              nvcomp_device nvcomp_fallback nvcomp_note nvcomp_off nvcomp_refused)
        if(TEST ${t})
            set_property(TEST ${t} PROPERTY LABELS card)
        endif()
    endforeach()
endif()
