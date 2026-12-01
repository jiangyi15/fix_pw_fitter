#!/usr/bin/env bash
# Test the tabpwa DEPENDENCY AppImage against a CLEAN COPY of the package.
#
# The image holds NO tabpwa and NO kernels: Python + the Python deps + the CUDA
# runtime + nvcc.  This script proves the documented workflow —
#
#     PYTHONPATH=<checkout>/src <image> ...
#
# — imports the checkout, builds kernels with the BUNDLED nvcc into a WRITABLE
# directory (the image itself is read-only), links the BUNDLED runtime, and
# computes an NLL with the reference backend (and the default CUDA backend when
# a device is present).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

APPDIR="$SCRIPT_DIR/AppDir"
# newest image, if build.sh produced several (cuda12 / cuda13)
APPIMAGE="$(ls -t "$SCRIPT_DIR"/tabpwa-python3.10-cuda*.AppImage 2>/dev/null | head -1 || true)"

# an artifact counts only when build.sh FINISHED it.  The AppDir needs its
# marker (`mv` out of the extraction temp is a cross-device copy, so a half tree
# has an AppRun and no marker); the image needs to be a non-empty executable,
# because appimagetool writes it AFTER the marker and a truncated squashfs (a
# full tmpfs) would otherwise win the `ls -t` race and satisfy step 0's
# NEGATIVE assertion without ever running.
if [ -x "$APPIMAGE" ] && [ -s "$APPIMAGE" ]; then
    APP="$APPIMAGE"
elif [ -x "$APPDIR/AppRun" ] && [ -f "$APPDIR/.tabpwa-complete" ]; then
    APP="$APPDIR/AppRun"
else
    if [ -s "$APPIMAGE" ] && [ ! -x "$APPIMAGE" ]; then
        echo "$APPIMAGE is not executable — chmod +x it (or set APPIMAGE)."
    else
        echo "No complete AppImage or AppDir (a partial build?). Run build.sh first."
    fi
    exit 1
fi
echo "target: $APP"

CLONE="$(mktemp -d)"
trap 'rm -rf "$CLONE"' EXIT
cp -r "$PROJECT_DIR/src" "$CLONE/"
cp -r "$PROJECT_DIR/tests" "$CLONE/"

echo "0. the image is a DEPENDENCY layer (no tabpwa, no kernels):"
if env -u PYTHONPATH "$APP" -c "import tabpwa" > /dev/null 2>&1; then
    echo "   FAIL: the image ships a tabpwa package"; exit 1
fi
echo "   import tabpwa without PYTHONPATH: fails (correct)"
env -u PYTHONPATH "$APP" -c "
import os
assert 'TABPWA_CUDA_DIR' not in os.environ, 'the phantom kernel-dir variable is back'
print('   no TABPWA_CUDA_DIR in the environment: OK')"

echo ""
echo "1. Python + deps:"
echo -n "   "; "$APP" --version
echo -n "   numpy "; "$APP" -c "import numpy; print(numpy.__version__)"
echo -n "   scipy "; "$APP" -c "import scipy; print(scipy.__version__)"

echo ""
echo "2. the CUDA runtime (the BUNDLED one):"
"$APP" -c "
import ctypes
for lib in ['libcudart.so']:                 # what tabpwa's kernels need
    ctypes.CDLL(lib); print(f'   {lib}: OK')
for lib in ['libcublas.so', 'libcufft.so']:  # bundled when the toolkit has them
    try:
        ctypes.CDLL(lib); print(f'   {lib}: OK')
    except OSError:
        print(f'   {lib}: not bundled (the toolkit root lacks it)')
lib = ctypes.CDLL('libcudart.so')
v = ctypes.c_int(); lib.cudaRuntimeGetVersion(ctypes.byref(v))
print(f'   version: {v.value // 1000}.{(v.value % 1000) // 10}')"

echo ""
echo "3. nvcc compilation (the BUNDLED toolkit):"
"$APP" -c "
import os, subprocess, tempfile
d = tempfile.mkdtemp()
src = os.path.join(d, 'x.cu')
open(src, 'w').write('#include <cuda_runtime.h>\n__global__ void k(){}\n')
r = subprocess.run(['nvcc', '-c', src, '-o', os.path.join(d, 'x.o')],
                   capture_output=True, text=True)
print('   OK' if r.returncode == 0 else '   FAIL: ' + r.stderr.strip()[-300:])
raise SystemExit(0 if r.returncode == 0 else 1)"

echo ""
echo "4. tabpwa from a CLEAN COPY on PYTHONPATH:"
PYTHONPATH="$CLONE/src:$CLONE" "$APP" -c "
import tabpwa
from tabpwa.backends import ALL_BACKENDS
print(f'   import: {tabpwa.__file__}')
print(f'   backends: {len(ALL_BACKENDS)}')"

echo ""
echo "5. a kernel builds into a WRITABLE TABPWA_BUILD_DIR and links the image's runtime:"
TABPWA_BUILD_DIR="$CLONE/build" PYTHONPATH="$CLONE/src:$CLONE" "$APP" -c "
import os, subprocess
from tabpwa.cuda.build import ensure
root = os.environ['TABPWA_BUILD_DIR']
p = ensure('kernels_v3.cu', 'libcuda_kernels_v3.so')
assert p, 'no kernel compiled — is a host gcc on PATH? (the image ships none)'
assert os.path.dirname(p) == os.path.join(root, 'cuda'), p
libs = [l.strip() for l in subprocess.run(['ldd', p], capture_output=True,
                                          text=True).stdout.splitlines()
        if 'cudart' in l]
assert libs and '/usr/lib/cuda/libcudart' in libs[0], libs
print('   kernel:', os.path.basename(p))
print('   cudart:', libs[0].split('=>')[-1].strip())"

echo ""
echo "6. an NLL from that copy (reference backend, then CUDA when a device exists):"
TABPWA_BUILD_DIR="$CLONE/build" PYTHONPATH="$CLONE/src:$CLONE" CLONE="$CLONE" "$APP" - <<'PY'
import os
import tests.conftest as cf
cf._generate_lineshape_tables()
from tabpwa import Fitter

cfg = os.path.join(os.environ["CLONE"], "tests/config_pwa.yml")
f = Fitter(cfg, backend="numpy_pwa")
f.apply_constrains()
x0 = f.initial_values(seed=1)
data, _st = f.generate_toy(x0, 500, seed=7, stats=True)
f.set_phsp(f.generate_phsp(2000, seed=8))
f.set_data(data)
nll, grad = f.get_nll(x0)
print(f"   numpy_pwa: nll = {float(nll):.6f}, {len(grad)} free parameters")

if not os.path.exists("/dev/nvidia0"):
    print("   cuda: no device here, skipped")
    raise SystemExit(0)
g = Fitter(cfg)                      # the model's default (a CUDA backend)
g.apply_constrains()
g.set_phsp(g.generate_phsp(2000, seed=8))
g.set_data(g.generate_toy(x0, 500, seed=7))
nll_c, grad_c = g.get_nll(x0)
print(f"   {type(g.backend).__name__}: nll = {float(nll_c):.6f} "
      f"(reference {float(nll):.6f}, {float(nll_c) - float(nll):+.2e})")
assert abs(float(nll_c) - float(nll)) < 1e-3 * max(abs(float(nll)), 1.0), \
    "the CUDA backend disagrees with the reference by more than 0.1 %"
PY

echo ""
echo "=== All tests passed ==="
