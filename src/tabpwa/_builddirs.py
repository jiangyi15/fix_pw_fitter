"""Where a kernel build writes: ONE directory for the ``.so`` and its ``.hash``.

A wheel install puts ``tabpwa/cuda`` (or ``tabpwa/cpu``) inside site-packages,
which is frequently NOT writable — and once a family ships as its own
distribution (``pip install tabpwa-cuda``) that is the normal case.  A build
that cannot write next to its sources must still produce its binary, so the
directory is resolved once, in this order:

1. ``TABPWA_BUILD_DIR`` — the build ROOT, always honoured (``~`` expanded,
   made absolute, created on demand by the caller).  ONE variable moves both
   the binaries and their companions, and the family keeps its PACKAGE
   subdirectory under it (``<root>/cuda``, ``<root>/cpu``).  One root is ONE
   tree: two installs pointed at the same root write the same file names, so
   the build key protects the binary/hash PAIR, not the path.
2. the PACKAGE directory, when it is writable — unchanged behaviour for a
   checkout, where a rebuilt binary is exactly what you want to see.
3. ``$XDG_CACHE_HOME/tabpwa/<install>/{cuda,cpu}`` (``~/.cache`` by default):
   the SAME layout as the package, under ONE per-install root (``<install>``
   is a digest of the package path, so two checkouts never share a directory,
   and a third family needs no new key).

The ``.so`` name still carries the variation tag and the ``.hash`` still
carries the build key (source + arch + toolchain), so a relocation never
accepts another machine's binary.
"""
import hashlib
import os
import tempfile


def dir_writable(path):
    """True when a file can actually be CREATED in *path*.

    ``os.access`` is wrong under root and on some network filesystems, so the
    check is a real create/unlink through a temporary file.
    """
    if not os.path.isdir(path):
        return False
    try:
        with tempfile.TemporaryFile(dir=path):
            pass
    except OSError:
        return False
    return True


def cache_root():
    """``$XDG_CACHE_HOME/tabpwa``, else ``~/.cache/tabpwa``."""
    base = (os.environ.get("XDG_CACHE_HOME")
            or os.path.join(os.path.expanduser("~"), ".cache"))
    return os.path.join(os.path.abspath(os.path.expanduser(base)), "tabpwa")


def install_key(install_dir):
    """A stable short digest of the INSTALL location (one cache bucket each).

    It is taken over the package root (``.../tabpwa``), not the family
    directory, so ``cuda`` and ``cpu`` land in one bucket, side by side.
    """
    path = os.path.abspath(install_dir)
    return hashlib.sha1(path.encode("utf-8")).hexdigest()[:12]


def family(package_dir):
    """The last path component: ``.../tabpwa/cuda`` -> ``"cuda"``."""
    return os.path.basename(os.path.normpath(os.path.abspath(package_dir)))


def build_dir(package_dir, *, shipped=False):
    """The writable directory for this family — see the module docstring.

    *shipped* marks a package that CAME WITH binaries (a platform wheel): it is
    never built into in place, because a rebuild would overwrite the wheel's own
    files — and a FAILED one would truncate them while the manifest still points
    at the file.  The last component is the family on every branch, so the cache
    layout is the package's own.
    """
    explicit = os.environ.get("TABPWA_BUILD_DIR")
    if explicit:
        root = os.path.abspath(os.path.expanduser(explicit))
    elif not shipped and dir_writable(package_dir):
        return os.path.abspath(package_dir)
    else:
        parent = os.path.dirname(os.path.abspath(package_dir))
        root = os.path.join(cache_root(), install_key(parent))
    result = os.path.join(root, family(package_dir))
    if shipped and os.path.realpath(result) == os.path.realpath(package_dir):
        # an explicit pin back at the package would defeat the rule above
        parent = os.path.dirname(os.path.abspath(package_dir))
        result = os.path.join(cache_root(), install_key(parent),
                              family(package_dir))
    return result
