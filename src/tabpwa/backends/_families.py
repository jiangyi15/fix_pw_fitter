"""Optional platform families: load them, tell "absent" from "broken".

``tabpwa.backends`` imports ``tabpwa.cuda.backends`` and ``tabpwa.cpu.backends``
for the registrations their modules perform, so an install may ship core alone
(or carry a family in its own distribution).  A family is a SUBPACKAGE, so a
split distribution keeps the same import path.

The absence test is deliberately narrow: the family PACKAGE counts as "not
installed" when a PARENT is missing (``tabpwa.cuda`` missing makes
``tabpwa.cuda.backends`` absent) or when the candidate's own package holds NO
CODE — an uninstall leaves unowned ``.so``/``.hash`` and ``__pycache__`` behind,
and that directory imports as an empty namespace package.  Everything else is a
BROKEN install and must raise: a missing dependency (``cffi``), a missing
submodule of a family that IS installed (``tabpwa.cuda.build``), or a missing
core module a family imports (``tabpwa.backends.cost_model``).  Reading any of
those as "no CUDA on this box" leaves the family half-registered and silently
fits a GPU machine on a NumPy reference.
"""
import importlib
import importlib.util

LOADED_FAMILIES = []


def _has_no_code(dotted):
    """Is *dotted*'s parent an EMPTY namespace (no code at all)?

    A directory left behind by an uninstall — an unowned ``.so``/``.hash``, a
    stale ``__pycache__`` — imports as an EMPTY namespace package, so the
    candidate is missing while its parent "exists".  That is an ABSENT family,
    not a broken one; otherwise `import tabpwa` fails after a normal uninstall
    of the split distribution.  ``origin is None`` is the discriminator (a
    namespace spec keeps it after import, where the loader becomes
    ``NamespaceLoader``).
    """
    parent = dotted.rpartition(".")[0]
    if not parent:
        return False
    try:
        spec = importlib.util.find_spec(parent)
    except (ImportError, ValueError):
        return True
    return spec is None or spec.origin is None


def is_absent(exc, module):
    """Did *exc* happen because *module* (or a PARENT of it) is not installed?

    A missing PARENT package is the vocabulary's absence.  The candidate's own
    name counts only for a TOP-LEVEL distribution (``tabpwa_cuda``) or when its
    parent holds no code at all (a leftover directory); a missing SUBMODULE of
    a package that exists is a broken install, not an absent family.
    """
    name = getattr(exc, "name", None) or ""
    if not name:
        return False
    if module.startswith(name + "."):
        return True
    if name == module:
        return True if "." not in module else _has_no_code(module)
    return False


def load_family(label, *candidates):
    """Import the first *candidate* that is installed; record *label*.

    Returns True when one was imported.  A missing dependency RAISES, so a
    broken install never looks like a box without the family.
    """
    for module in candidates:
        try:
            importlib.import_module(module)
        except ModuleNotFoundError as exc:
            if not is_absent(exc, module):
                raise
            continue
        LOADED_FAMILIES.append(label)
        return True
    return False
