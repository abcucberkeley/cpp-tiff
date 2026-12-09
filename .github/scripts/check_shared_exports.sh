#!/bin/bash
# Prints the names that two shared libraries both export (both define in their dynamic symbol tables), and fails if
# there is any. A process that loads both binds every reference to such a name to whichever library was loaded first
# (on Linux, into the global scope; on macOS, with flat namespaces), so that one library's calls can run the other's
# function of that name: cpp-tiff and cpp-zarr, loaded together by Python or MATLAB, must not share one.
# Not counted: the names the linker defines in every ELF library (_edata, _end, __bss_start, _init, _fini).
# Each line: the name, its nm type in the first and in the second library (T code, D/B data, W/V weak, i ifunc,
# u unique), and its demangled form if it is a C++ name.
# usage: check_shared_exports.sh <library A> <library B>   (exit 0: none shared, 1: some shared, 2: usage, or nm fails
#        on either library or finds no export in it, as for a file that is not a shared library)
set -uo pipefail
export LC_ALL=C
[ $# -eq 2 ] || { echo "usage: $0 <library A> <library B>"; exit 2; }
for f in "$1" "$2"; do [ -f "$f" ] || { echo "no library at $f"; exit 2; }; done
# name and type of each defined dynamic export, the version suffix (@VER, @@VER) dropped (a Mach-O name has one
# more _ in front, taken off here)
case "$(uname -s)" in
    Darwin) exports(){ nm -gU "$1" | awk 'NF >= 3 {print $3, $2}' | sed 's/^_//'; } ;;
    *)      exports(){ nm -D --defined-only "$1" | awk 'NF >= 3 {print $3, $2}' | sed 's/@[^ ]*//'; } ;;
esac
linker='^(_edata|_end|__bss_start|_init|_fini)$'
a=$(exports "$1" | { grep -vE "${linker%\$}( |\$)" || true; } | sort -u -k1,1) || { echo "nm failed on $1"; exit 2; }
b=$(exports "$2" | { grep -vE "${linker%\$}( |\$)" || true; } | sort -u -k1,1) || { echo "nm failed on $2"; exit 2; }
shared=$(join -j 1 <(printf '%s\n' "$a") <(printf '%s\n' "$b"))
na=$(printf '%s' "$a" | grep -c .); nb=$(printf '%s' "$b" | grep -c .)
[ "$na" -gt 0 ] || { echo "no exports found in $1"; exit 2; }
[ "$nb" -gt 0 ] || { echo "no exports found in $2"; exit 2; }
n=$(printf '%s' "$shared" | grep -c . || true)
echo "$1: $na exports; $2: $nb exports; $n exported by both"
[ "$n" -eq 0 ] && exit 0
printf '%s\n' "$shared" | while read -r name ta tb; do
    d=$(printf '%s\n' "$name" | c++filt -n)
    if [ "$d" != "$name" ]; then printf '%s %s %s  %s\n' "$name" "$ta" "$tb" "$d"; else printf '%s %s %s\n' "$name" "$ta" "$tb"; fi
done
exit 1
