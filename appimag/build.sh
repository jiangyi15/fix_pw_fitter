#!/usr/bin/env bash
# Build the tabpwa DEPENDENCY AppImage: Python 3.10, the Python deps, the CUDA
# runtime and the CUDA toolkit (nvcc) found in TABPWA_CUDA_ROOT — the major is
# taken FROM the toolkit and names the image, so a CUDA 13 env builds
# `…-cuda13.AppImage` and a 12.x env `…-cuda12.AppImage`.
#
# It contains NO tabpwa package — that is the point: run a CHECKOUT against it
#
#     PYTHONPATH=/path/to/tabpwa/src ./tabpwa-python3.10-cuda12.AppImage -c "import tabpwa"
#
# and tabpwa builds its kernels ON FIRST USE with the bundled nvcc (measured:
# ~3-4 s per kernel in one process, i.e. ~2-3 min for the whole set) into the
# checkout's own directory when it is writable, else
# `$XDG_CACHE_HOME/tabpwa/<install>/{cuda,cpu}` (src/tabpwa/_builddirs.py).
#
# Prebuilt kernels CANNOT be shipped here: the build key covers the target
# arch, the nvcc version and the source digest, so a kernel built inside the
# image would be stale for whatever checkout the user brings — and shipping the
# sources it was built from would mean shipping tabpwa, which this image must
# not do.  The image ships NO C/C++ compiler either: nvcc's host stage and
# tabpwa's `detect_gcc()` both need the HOST's gcc/g++, so a source build needs
# one on PATH (this is the one dependency the image cannot carry usefully).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
BASE_APPIMAGE="${BASE_APPIMAGE:-$SCRIPT_DIR/python3.10.8-cp310-cp310-manylinux2014_x86_64.AppImage}"
APPIMAGETOOL="${APPIMAGETOOL:-$SCRIPT_DIR/appimagetool-x86_64.AppImage}"
APP_DIR="$SCRIPT_DIR/AppDir"
OUTPUT="${OUTPUT:-}"                       # defaulted once the major is known
# a conda prefix (or /usr/local/cuda) holding a toolkit: bin/nvcc,
# lib{,64}/libcudart.so.<major>, nvvm/, targets/.  One env per major — on this box `code` is CUDA 13.4 and
# `cu12` is 12.9; the RUNTIME major and nvcc must agree (checked below), and
# nothing else here assumes a version.
find_cuda_root() {
    local c
    for c in "${TABPWA_CUDA_ROOT:-}" "${CONDA_PREFIX:-}" \
             /home/jiangy/miniconda3/envs/code \
             /home/jiangy/miniconda3/envs/cu12 \
             /home/jiangy/miniconda3; do
        [ -n "$c" ] || continue
        if [ -x "$c/bin/nvcc" ] && \
           ls "$c"/lib*/libcudart.so.[0-9]* > /dev/null 2>&1; then
            printf '%s\n' "$c"
            return 0
        fi
    done
    return 1
}

step() { echo "=== $1 ==="; }
die() { echo "ERROR: $*" >&2; exit 1; }

# ── 0. the inputs exist ────────────────────────────────────────────────
[ -f "$BASE_APPIMAGE" ] || die "missing base AppImage: $BASE_APPIMAGE
  Download a python3.10 manylinux2014 AppImage from
  https://github.com/niess/python-appimage/releases (or set BASE_APPIMAGE)."
[ -x "$BASE_APPIMAGE" ] || chmod +x "$BASE_APPIMAGE" 2>/dev/null || die \
  "cannot make $BASE_APPIMAGE executable (a read-only download mount?)"
if [ -f "$APPIMAGETOOL" ]; then
    [ -x "$APPIMAGETOOL" ] || chmod +x "$APPIMAGETOOL" 2>/dev/null || die \
      "cannot make $APPIMAGETOOL executable (its permissions, not the image)"
fi
CUDA_ROOT="$(find_cuda_root)" || die "no CUDA toolkit found
  Set TABPWA_CUDA_ROOT to a conda prefix that has bin/nvcc,
  lib/libcudart.so.<major>, nvvm/ and targets/."
CUDA_VER="$("$CUDA_ROOT/bin/nvcc" --version | sed -n 's/.*release \([0-9.]*\).*/\1/p' | head -1)" \
    || die "'nvcc --version' failed in $CUDA_ROOT"
[ -n "$CUDA_VER" ] || die "cannot read the CUDA version from $CUDA_ROOT/bin/nvcc"
CUDA_MAJOR="${CUDA_VER%%.*}"
# the runtime the image ships must be the one THIS nvcc links against (a prefix
# upgraded across a major keeps both, so a plain "lowest" pick would be wrong),
# and its DIRECTORY is derived from that same major: a glob that missed would
# make `dirname ""` return `.` — a relative path, and the script is inside a
# temp directory by the time it copies, so a "../libcudart" in there would be
# bundled instead (an artefact-corruption path, not a footgun)
CUDA_LIBDIR="$(ls -d "$CUDA_ROOT"/lib*/libcudart.so."$CUDA_MAJOR"* 2>/dev/null | head -1 || true)"
CUDA_LIBDIR="${CUDA_LIBDIR%/*}"
case "$CUDA_LIBDIR" in
    ""|.|"$CUDA_ROOT") die "nvcc is $CUDA_VER but there is no \
libcudart.so.$CUDA_MAJOR under $CUDA_ROOT/lib{,64}" ;;
esac
[ -d "$CUDA_LIBDIR" ] || die "$CUDA_LIBDIR is not a directory"
OUTPUT="${OUTPUT:-$SCRIPT_DIR/tabpwa-python3.10-cuda$CUDA_MAJOR.AppImage}"
echo "toolkit: $CUDA_ROOT (CUDA $CUDA_VER, runtime libcudart.so.$CUDA_MAJOR)"
echo "output:  $OUTPUT"

rm -rf "$APP_DIR"

# ── 1. base Python ─────────────────────────────────────────────────────
step "Extract base Python 3.10"
EXTRACT_DIR=""
EXTRACT_LOG=""
trap 'rm -rf "${EXTRACT_DIR:-}" "${EXTRACT_LOG:-}"' EXIT
EXTRACT_DIR="$(mktemp -d)"
EXTRACT_LOG="$(mktemp)"
# keep the log: the realistic failures here (a full tmpfs, no FUSE, a corrupt
# download) only say so on stderr, and this is the one step that needs GBs
(cd "$EXTRACT_DIR" && "$BASE_APPIMAGE" --appimage-extract > "$EXTRACT_LOG" 2>&1) || \
  die "the base AppImage failed to extract: $(tail -3 "$EXTRACT_LOG")"
[ -d "$EXTRACT_DIR/squashfs-root" ] || die \
  "no squashfs-root in $EXTRACT_DIR: $(tail -3 "$EXTRACT_LOG")"
mv "$EXTRACT_DIR/squashfs-root" "$APP_DIR"
rm -rf "$EXTRACT_DIR" "$EXTRACT_LOG"
unset EXTRACT_DIR EXTRACT_LOG      # the EXIT trap must not re-remove a reused name

# ── 2. Python dependencies (Tsinghua mirror for speed) ─────────────────
step "Install Python deps"
"$APP_DIR/AppRun" -m ensurepip --upgrade > /dev/null 2>&1
PIP="$APP_DIR/AppRun -m pip install --no-input -i https://pypi.tuna.tsinghua.edu.cn/simple"
$PIP --upgrade pip wheel setuptools > /dev/null 2>&1
$PIP numpy scipy pyyaml matplotlib cffi sympy onnx onnxruntime pytest > /dev/null 2>&1
rm -rf "$APP_DIR/root/.cache/pip"

# ── 3. the CUDA runtime ────────────────────────────────────────────────
step "Bundle the CUDA $CUDA_MAJOR runtime"
CUDA_LIB="$APP_DIR/usr/lib/cuda"
mkdir -p "$CUDA_LIB"
for lib in libcudart.so libcublas.so libcublasLt.so libcufft.so libcurand.so; do
    n=$(find "$CUDA_LIBDIR" -maxdepth 1 -name "${lib}*" -not -name "*.a" 2>/dev/null \
        | wc -l) || n=0
    find "$CUDA_LIBDIR" -maxdepth 1 -name "${lib}*" -not -name "*.a" 2>/dev/null \
        | while read -r f; do cp -aL "$f" "$CUDA_LIB/"; done
    [ "$n" -gt 0 ] && echo "  $lib ($n file(s))" || echo "  $lib: NOT in $CUDA_LIBDIR"
done
ls "$CUDA_LIB"/libcudart.so."$CUDA_MAJOR" > /dev/null 2>&1 || die \
  "the image has no libcudart.so.$CUDA_MAJOR — the runtime copy failed"
find "$CUDA_LIB" -name "*.so*" -exec strip --strip-unneeded {} \; 2>/dev/null || true

# ── 4. the CUDA toolkit (nvcc + headers + compilation tools) ──────────
step "Bundle the CUDA $CUDA_VER toolkit"
CUDA_TK="$APP_DIR/usr/local/cuda"
mkdir -p "$CUDA_TK/bin" "$CUDA_TK/nvvm/bin" "$CUDA_TK/nvvm/lib64"
mkdir -p "$CUDA_TK/nvvm/libdevice" "$CUDA_TK/lib64" "$CUDA_TK/targets"

for tool in nvcc nvcc.profile ptxas nvlink bin2c cudafe++ fatbinary __nvcc_device_query; do
    [ -f "$CUDA_ROOT/bin/$tool" ] && cp -L "$CUDA_ROOT/bin/$tool" "$CUDA_TK/bin/"
done
cp -rL "$CUDA_ROOT/bin/crt" "$CUDA_TK/bin/"

cp -L "$CUDA_ROOT/nvvm/bin/cicc" "$CUDA_TK/nvvm/bin/"
cp -L "$CUDA_ROOT/nvvm/lib64/libnvvm"* "$CUDA_TK/nvvm/lib64/"
cp -L "$CUDA_ROOT/nvvm/libdevice/"* "$CUDA_TK/nvvm/libdevice/"
cp -rL "$CUDA_ROOT/targets" "$CUDA_TK/"

# ── 5. AppRun: environment only, no tabpwa ─────────────────────────────
step "Create AppRun"
cat > "$APP_DIR/AppRun" << 'APPRUN'
#!/bin/bash
# Dependency layer: Python + Python deps + CUDA, and NO tabpwa.
# Use a checkout:  PYTHONPATH=/path/to/tabpwa/src ./tabpwa-python3.10-cuda12.AppImage ...
SELF="$(cd "$(dirname "$0")" && pwd)"
export LD_LIBRARY_PATH="$SELF/usr/lib/cuda:$SELF/usr/local/cuda/lib64:$SELF/usr/local/cuda/nvvm/lib64:${LD_LIBRARY_PATH:-}"
export PATH="$SELF/usr/local/cuda/bin:$SELF/usr/local/cuda/nvvm/bin:${PATH:-}"
export CUDA_PATH="$SELF/usr/local/cuda"
export CUDA_HOME="$CUDA_PATH"
# the image's pinned deps win over a user's ~/.local (PYTHONPATH still works)
export PYTHONNOUSERSITE=1
PYTHON="$SELF/opt/python3.10/bin/python3.10"
exec "$PYTHON" "$@"
APPRUN
chmod +x "$APP_DIR/AppRun"

# ── 6. Desktop file ────────────────────────────────────────────────────
cat > "$APP_DIR/tabpwa.desktop" << EOF
[Desktop Entry]
Name=tabpwa (Python 3.10 + CUDA $CUDA_MAJOR)
Exec=AppRun
Icon=tabpwa
Terminal=true
Type=Application
Categories=Science;Physics;
EOF

# ── 7. Smoke tests ─────────────────────────────────────────────────────
step "Smoke tests"
echo -n "  Python: "; $APP_DIR/AppRun --version
echo -n "  numpy:  "; $APP_DIR/AppRun -c "import numpy; print(numpy.__version__)"
echo -n "  cudart: "; $APP_DIR/AppRun -c "
import ctypes
lib = ctypes.CDLL('libcudart.so')
v = ctypes.c_int()
lib.cudaRuntimeGetVersion(ctypes.byref(v))
print(f'CUDA {v.value // 1000}.{(v.value % 1000) // 10}')"
echo -n "  nvcc:   "; $APP_DIR/AppRun -c "
import subprocess
r = subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
print('OK', (r.stdout.splitlines() or [''])[-1] if r.returncode == 0 else 'FAIL')
raise SystemExit(0 if r.returncode == 0 else 1)"
echo -n "  nvcc compile: "; $APP_DIR/AppRun -c "
import os, subprocess, tempfile
d = tempfile.mkdtemp()
src = os.path.join(d, 'x.cu')
open(src, 'w').write('#include <cuda_runtime.h>\n__global__ void k(){}\n')
r = subprocess.run(['nvcc', '-c', src, '-o', os.path.join(d, 'x.o')],
                   capture_output=True, text=True)
print('OK' if r.returncode == 0 else 'FAIL: ' + r.stderr.strip()[-300:])
raise SystemExit(0 if r.returncode == 0 else 1)"

step "Smoke test: the image is a DEPENDENCY layer (no tabpwa inside)"
if env -u PYTHONPATH "$APP_DIR/AppRun" -c "import tabpwa" > /dev/null 2>&1; then
    die "the image imports tabpwa: it must contain dependencies only"
fi
echo "  import tabpwa without PYTHONPATH: fails (correct)"

TMP_CHECK="$(mktemp -d)"
trap 'rm -rf "$TMP_CHECK" "${EXTRACT_DIR:-}" "${EXTRACT_LOG:-}"' EXIT
cp -r "$PROJECT_DIR/src" "$TMP_CHECK/"
TABPWA_BUILD_DIR="$TMP_CHECK/build" PYTHONPATH="$TMP_CHECK/src" \
$APP_DIR/AppRun -c "
import os, subprocess
import tabpwa
from tabpwa.cuda.build import ensure
print('  import:', tabpwa.__file__)
root = os.environ['TABPWA_BUILD_DIR']
p = ensure('kernels_v3.cu', 'libcuda_kernels_v3.so')
assert p, 'no kernel compiled — is a host gcc on PATH? (the image ships none)'
assert os.path.dirname(p) == os.path.join(root, 'cuda'), p
libs = [l.strip() for l in subprocess.run(['ldd', p], capture_output=True,
                                          text=True).stdout.splitlines()
        if 'cudart' in l]
assert libs and '/usr/lib/cuda/libcudart' in libs[0], libs
print('  kernel:', os.path.basename(p), '->', libs[0].split('=>')[-1].strip())
"

# the AppDir is COMPLETE from here: `mv` out of the extraction temp is a
# cross-device recursive copy, so an interrupted build leaves a half tree that
# this marker (written last) is what tells apart
touch "$APP_DIR/.tabpwa-complete"

# ── 8. Package ─────────────────────────────────────────────────────────
if [ -f "$APPIMAGETOOL" ]; then
    step "Create AppImage"
    # Stage NEXT TO the output, under a name the image glob test.sh uses
    # (`tabpwa-python3.10-cuda*.AppImage`) cannot match, because it starts with
    # a dot.  Both halves matter: a truncated squashfs (a full tmpfs, or
    # appimagetool dying on FUSE) must never be the newest `*.AppImage`, which
    # is what test.sh would pick; and the final `mv` must be a RENAME, not a
    # copy — `OUTPUT` is overridable, so staging in the checkout and moving to
    # another filesystem would leave a partial, executable, non-empty `$OUTPUT`
    # if the copy died.
    [ -d "$OUTPUT" ] && die "OUTPUT must be a file, not a directory: $OUTPUT"
    OUT_DIR="$(dirname "${OUTPUT%/}")"
    mkdir -p "$OUT_DIR"
    rm -f "$OUT_DIR"/.tabpwa-staging-cuda"$CUDA_MAJOR".*   # orphans of a SIGKILL
    OUT_TMP="$OUT_DIR/.tabpwa-staging-cuda$CUDA_MAJOR.$$"
    trap 'rm -f "${OUT_TMP:-}"; rm -rf "${TMP_CHECK:-}"' EXIT
    ARCH=x86_64 "$APPIMAGETOOL" "$APP_DIR" "$OUT_TMP" || \
        die "appimagetool failed (its own message is above)"
    [ -s "$OUT_TMP" ] || die "appimagetool produced no image at $OUT_TMP"
    mv -f "$OUT_TMP" "$OUTPUT" || die "cannot move $OUT_TMP to $OUTPUT"
    ls -lh "$OUTPUT"
else
    echo "AppDir ready at $APP_DIR (no appimagetool: set APPIMAGETOOL to build the image)"
fi
echo "Done."
