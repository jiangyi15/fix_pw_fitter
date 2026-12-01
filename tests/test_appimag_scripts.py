"""The AppImage scripts: syntax, residue, and the rules the review loop found.

The image itself cannot be built in this tree (no base AppImage), so what is
gated is the SCRIPT logic — the part every one of those findings lived in:

* both scripts parse (`bash -n`),
* the residue the series removed cannot come back (a kernel directory in the
  image, the phantom `TABPWA_CUDA_DIR` assignment, `os.environ.clear()`, another
  checkout's path),
* the packaging block, run against stub `appimagetool`s: a FAILING tool leaves
  no file the image glob would pick, a succeeding one leaves exactly `$OUTPUT`,
  and a directory `OUTPUT` is refused,
* `test.sh` selects only a FINISHED artifact: an AppDir needs its marker and an
  image must be non-empty and executable (a zero-length file beside a marked
  AppDir must not win).
"""
import fnmatch
import glob
import os
import shutil
import subprocess

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS = os.path.join(ROOT, "appimag")


def _bash():
    if shutil.which("bash") is None:
        pytest.skip("no bash")
    return "bash"


def _read(name):
    with open(os.path.join(SCRIPTS, name)) as fh:
        return fh.read()


# ── the artefacts exist and parse ────────────────────────────────────

def test_both_scripts_parse():
    for name in ("build.sh", "test.sh"):
        r = subprocess.run([_bash(), "-n", os.path.join(SCRIPTS, name)],
                           capture_output=True, text=True)
        assert r.returncode == 0, (name, r.stderr[-800:])


def test_the_removed_residue_cannot_come_back():
    """Each item was a real defect: a kernel directory no loader reads, a
    phantom variable, a test that measured the HOST toolkit, another checkout."""
    build, test = _read("build.sh"), _read("test.sh")
    assert "usr/lib/tabpwa" not in build          # the image ships no kernels
    assert "usr/lib/tabpwa" not in test
    for text in (build, test):
        assert "project71" not in text
        assert "environ.clear" not in text
        # the variable may be ASSERTED ABSENT, never set/exported
        assert "TABPWA_CUDA_DIR=" not in text
        assert "os.environ['TABPWA_CUDA_DIR']" not in text
        assert 'os.environ["TABPWA_CUDA_DIR"]' not in text
    # the negative assertion itself is the guard
    assert "TABPWA_CUDA_DIR' not in os.environ" in test


def test_the_series_fixes_are_still_in_the_scripts():
    """Text-level pins for rules a behavioural test here cannot reach without a
    real base AppImage or a toolkit — each was a review finding, and a revert of
    any of them changes behaviour while the packaging/selection tests stay
    green."""
    build, test = _read("build.sh"), _read("test.sh")
    # extraction in a PRIVATE temp: the fixed, world-writable /tmp/squashfs-root
    # let another user plant the tree that `mv` would install
    assert 'EXTRACT_DIR="$(mktemp' in build
    assert 'mv "$EXTRACT_DIR/squashfs-root" "$APP_DIR"' in build
    # the DOCUMENTED workflow exports PYTHONPATH=<checkout>/src; neither script
    # may let that change its verdict -- every negative check must clear it
    assert build.count("env -u PYTHONPATH") >= 1
    assert test.count("env -u PYTHONPATH") >= 2
    # build.sh PRODUCES the marker test.sh consumes
    assert 'touch "$APP_DIR/.tabpwa-complete"' in build
    # the runtime directory is derived from the MAJOR and must be real
    assert 'libcudart.so."$CUDA_MAJOR"*' in build
    assert '""|.|"$CUDA_ROOT")' in build
    # a failing `nvcc --version` is reported, not a silent abort
    assert "nvcc --version' failed" in build
    # the image ships no kernel directory, and build.sh knows no such variable
    assert "usr/lib/tabpwa" not in build
    assert "TABPWA_CUDA_DIR" not in build


# ── the packaging block, against a stub appimagetool ─────────────────

def _packaging_block(tmp_path):
    text = _read("build.sh")
    start = text.index("# ── 8. Package")
    end = text.index('echo "Done."')
    block = tmp_path / "pkg.sh"
    block.write_text(text[start:end])
    return block


def _tool(tmp_path, name, body):
    path = tmp_path / name
    path.write_text("#!/bin/sh\n" + body + "\n")
    path.chmod(0o755)
    return str(path)


def _run_packaging(tmp_path, tool, output):
    block = _packaging_block(tmp_path)
    appdir = tmp_path / "AppDir"
    appdir.mkdir(exist_ok=True)
    (appdir / "x").touch()
    env = dict(os.environ, APPIMAGETOOL=tool, APP_DIR=str(appdir),
               SCRIPT_DIR=str(tmp_path), OUTPUT=output, CUDA_MAJOR="13",
               TMP_CHECK="")
    script = tmp_path / "run.sh"
    script.write_text(
        "set -euo pipefail\n"
        "step() { echo \"=== $1 ===\"; }\n"
        "die() { echo \"ERROR: $*\" >&2; exit 1; }\n"
        f"source {block}\n")
    r = subprocess.run([_bash(), str(script)], capture_output=True, text=True,
                       env=env, cwd=str(tmp_path))
    return r


def test_a_failing_appimagetool_leaves_nothing_the_image_glob_would_pick(tmp_path):
    """A truncated squashfs (a full tmpfs, or FUSE missing) must not become the
    newest `*.AppImage` -- `test.sh` would then run the contract against it."""
    out = str(tmp_path / "out" / "tabpwa-python3.10-cuda13.AppImage")
    os.makedirs(os.path.dirname(out))
    tool = _tool(tmp_path, "tool_fail",
                 'dd if=/dev/zero of="$2" bs=4096 count=1 2>/dev/null\n'
                 'echo "FUSE not available" >&2\nexit 1')
    r = _run_packaging(tmp_path, tool, out)
    assert r.returncode != 0
    assert "appimagetool failed" in r.stderr
    picked = glob.glob(os.path.join(os.path.dirname(out),
                                    "tabpwa-python3.10-cuda*.AppImage"))
    assert picked == [], picked
    assert os.listdir(os.path.dirname(out)) == []


def test_the_staging_name_is_invisible_to_the_image_glob(tmp_path):
    """The staging name IS the fix: `$OUTPUT.tmp.AppImage` matched the glob, so a
    truncated squashfs stayed selectable under a longer name."""
    out = str(tmp_path / "out" / "tabpwa-python3.10-cuda13.AppImage")
    os.makedirs(os.path.dirname(out))
    name_file = tmp_path / "staging_name"
    tool = _tool(tmp_path, "tool_name",
                 f'printf "%s" "$(basename "$2")" > {name_file}\n'
                 'dd if=/dev/zero of="$2" bs=1 count=1 2>/dev/null\nexit 1')
    r = _run_packaging(tmp_path, tool, out)
    assert r.returncode != 0
    name = name_file.read_text()
    assert name.startswith(".tabpwa-staging-cuda13."), name
    assert not fnmatch.fnmatch(name, "tabpwa-python3.10-cuda*.AppImage"), name


def test_a_successful_package_leaves_exactly_the_output(tmp_path):
    out = str(tmp_path / "out" / "tabpwa-python3.10-cuda13.AppImage")
    os.makedirs(os.path.dirname(out))
    tool = _tool(tmp_path, "tool_ok",
                 'dd if=/dev/zero of="$2" bs=4096 count=1 2>/dev/null\nexit 0')
    r = _run_packaging(tmp_path, tool, out)
    assert r.returncode == 0, r.stderr
    assert os.listdir(os.path.dirname(out)) == [os.path.basename(out)]


def test_a_directory_output_is_refused(tmp_path):
    """`OUTPUT=/dist/` used to print `Done.` and hide the image inside it."""
    out_dir = tmp_path / "dist"
    out_dir.mkdir()
    tool = _tool(tmp_path, "tool_ok", "exit 0")
    r = _run_packaging(tmp_path, tool, str(out_dir) + "/")
    assert r.returncode != 0
    assert "must be a file, not a directory" in r.stderr
    assert os.listdir(out_dir) == []


# ── which artifact test.sh runs the contract against ────────────────

def _fake_checkout(tmp_path):
    proj = tmp_path / "proj"
    (proj / "appimag").mkdir(parents=True)
    for name in ("build.sh", "test.sh"):
        shutil.copy(os.path.join(SCRIPTS, name), proj / "appimag" / name)
    (proj / "src").mkdir()
    (proj / "tests").mkdir()
    return proj


def _run_test_sh(proj):
    return subprocess.run([_bash(), str(proj / "appimag" / "test.sh")],
                          capture_output=True, text=True)


def _appdir(proj, marked):
    ad = proj / "appimag" / "AppDir"
    ad.mkdir(exist_ok=True)
    run = ad / "AppRun"
    run.write_text("#!/bin/sh\nexit 1\n")      # any non-zero: "no tabpwa here"
    run.chmod(0o755)
    if marked:
        (ad / ".tabpwa-complete").touch()
    return run


def test_the_callers_pythonpath_cannot_fake_a_tabpwa_inside_the_image(tmp_path):
    """The documented use EXPORTS `PYTHONPATH=<checkout>/src`, so a check that
    does not clear it reports the checkout as living in the image."""
    import sys

    proj = _fake_checkout(tmp_path)
    pkg = proj / "src" / "tabpwa"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    ad = proj / "appimag" / "AppDir"
    ad.mkdir()
    run = ad / "AppRun"
    # a real python WITHOUT site-packages: the host may have tabpwa installed,
    # which would make "import tabpwa" succeed for the wrong reason
    run.write_text(f'#!/bin/sh\nexec "{sys.executable}" -S "$@"\n')
    run.chmod(0o755)
    (ad / ".tabpwa-complete").touch()
    # the control: the same checkout IS importable with PYTHONPATH (otherwise a
    # child that never ran would "fail" the same way and the gate proves nothing)
    ctl = subprocess.run([sys.executable, "-S", "-c", "import tabpwa"],
                         env=dict(os.environ, PYTHONPATH=str(proj / "src")),
                         capture_output=True, text=True, cwd="/")
    assert ctl.returncode == 0, ("no positive control: the fake checkout is not "
                                 f"importable: {ctl.stderr[-400:]}")
    env = dict(os.environ, PYTHONPATH=str(proj / "src"))
    r = subprocess.run([_bash(), str(proj / "appimag" / "test.sh")],
                       capture_output=True, text=True, env=env)
    assert "fails (correct)" in r.stdout, r.stdout
    assert "the image ships a tabpwa package" not in r.stdout
    # ... and the SAME runner must SEE the checkout when the PYTHONPATH is kept:
    # an interpreter that cannot exec "fails" identically and would satisfy the
    # negative assertion above for the wrong reason
    pos = subprocess.run([str(run), "-c", "import tabpwa"],
                         env=dict(os.environ, PYTHONPATH=str(proj / "src")),
                         capture_output=True, text=True)
    assert pos.returncode == 0, ("the fake AppRun cannot run the checkout it is "
                                 f"given: {pos.stderr[-400:]}")


def test_a_marked_appdir_is_the_target(tmp_path):
    proj = _fake_checkout(tmp_path)
    run = _appdir(proj, marked=True)
    r = _run_test_sh(proj)
    assert f"target: {run}" in r.stdout, r.stdout


def test_an_unmarked_appdir_is_refused(tmp_path):
    """A half-copied tree (a cross-device `mv` interrupted) has an AppRun and no
    marker; its missing interpreter would satisfy the negative assertion."""
    proj = _fake_checkout(tmp_path)
    run = _appdir(proj, marked=False)
    r = _run_test_sh(proj)
    assert r.returncode != 0
    assert "No complete AppImage or AppDir" in r.stdout
    assert "target:" not in r.stdout
    assert str(run) not in r.stdout


def test_a_zero_length_image_does_not_beat_a_marked_appdir(tmp_path):
    proj = _fake_checkout(tmp_path)
    run = _appdir(proj, marked=True)
    image = proj / "appimag" / "tabpwa-python3.10-cuda13.AppImage"
    image.touch()
    image.chmod(0o755)                          # executable but EMPTY
    r = _run_test_sh(proj)
    assert f"target: {run}" in r.stdout, r.stdout
    assert f"target: {image}" not in r.stdout
