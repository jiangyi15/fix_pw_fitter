"""Auto-generate the model index/pages from the model REGISTRIES.

The registries are the lookup tables the builders use: ``ALL_MODELS`` for
particle/basis models, ``AMPLITUDE_MODELS``, ``ALL_DECAY_MODELS``, and the
backend registry (``UNIVERSAL_BACKENDS`` + ``MODEL_BACKENDS``).  This
extension renders one table + one page per registered entry at build time, so
the docs index cannot drift from the code.

Output (under ``docs/generated/``, git-ignored, rebuilt every time)::

    generated/models_index.md
    generated/models/<kind>/<name>.md
    generated/backends_index.md
    generated/backends/<model>/<name>.md

The whole tree is written by :func:`write_generated`; the Sphinx hook calls it
on ``builder-inited`` (before the sources are read), and the test calls the
same function so the gate does not need a full Sphinx build.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["collect_models", "render_index", "render_page", "write_generated",
           "collect_backends", "render_backends_index", "render_backend_page"]

_KINDS = (
    ("amplitude", "Amplitude models",
     "tabpwa.amp_model", "AMPLITUDE_MODELS"),
    ("particle", "Particle / basis models",
     "tabpwa.particle_model.base", "ALL_MODELS"),
    ("decay", "Decay models",
     "tabpwa.decay_tree", "ALL_DECAY_MODELS"),
)


def _slug(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def _summary(cls):
    doc = (cls.__doc__ or "").strip()
    if not doc:
        return "—"
    first = re.sub(r"`+", "", doc.splitlines()[0]).strip().rstrip("\\")
    first = re.sub(r"\s+", " ", first).replace("|", r"\|")
    return first or "—"


def _fence(text):
    """A backtick fence longer than any run inside *text* (at least 4)."""
    runs = [len(r) for r in re.findall(r"`+", text)]
    return "`" * max(4, (max(runs) + 1) if runs else 4)


def _docstring(cls):
    return (cls.__doc__ or "").strip()


def collect_models():
    """``[(kind, name, cls), ...]`` from the three registries.

    Imported lazily so the module itself needs no ``tabpwa`` import (the
    Sphinx config can load it without the package).
    """
    import importlib

    out = []
    for kind, _title, module, attr in _KINDS:
        registry = getattr(importlib.import_module(module), attr)
        for name in sorted(registry):
            out.append((kind, str(name), registry[name]))
    return out


def _class_path(cls):
    return f"{cls.__module__}.{cls.__qualname__}"


def _defaults_block(cls):
    """Amplitude models expose ``default_scalar_defaults``; show it if set."""
    defaults = getattr(cls, "default_scalar_defaults", None)
    if not defaults:
        return ""
    items = ", ".join(f"`{k}`={v!r}" for k, v in sorted(defaults.items()))
    return f"\n## Default scalar parameters\n\n{items}\n"


def render_page(kind, name, cls):
    title = _KINDS_BY_KIND[kind][1].rstrip("s")
    body = (
        f"# `{name}`\n\n"
        f"| field | value |\n|---|---|\n"
        f"| kind | {title} |\n"
        f"| class | `{_class_path(cls)}` |\n"
        f"| module | `{cls.__module__}` |\n"
    )
    doc = _docstring(cls)
    if doc:
        fence = _fence(doc)
        body += f"\n## Documentation\n\n{fence}text\n{doc}\n{fence}\n"
    body += _defaults_block(cls)
    return body


def render_index(records):
    by_kind = {}
    for kind, name, cls in records:
        by_kind.setdefault(kind, []).append((name, cls))
    lines = [
        "# Model index",
        "",
        "Auto-generated from the model registries (`AMPLITUDE_MODELS`, "
        "`ALL_MODELS`, `ALL_DECAY_MODELS`).  Do not edit: it is rebuilt on "
        "every documentation build.",
        "",
    ]
    toctree = ["```{toctree}", ":hidden:", ""]
    for kind, title, _module, _attr in _KINDS:
        rows = sorted(by_kind.get(kind, []))
        lines += [f"## {title}", "",
                  "| name | class | module | summary |",
                  "|---|---|---|---|"]
        for name, cls in rows:
            link = f"models/{kind}/{_slug(name)}.md"
            lines.append(
                f"| [`{name}`]({link}) | `{cls.__name__}` | "
                f"`{cls.__module__}` | {_summary(cls)} |")
            toctree.append(f"models/{kind}/{_slug(name)}")
        lines.append("")
    toctree.append("```")
    lines += toctree
    return "\n".join(lines) + "\n"


_KINDS_BY_KIND = {kind: (kind, title, module, attr)
                  for kind, title, module, attr in _KINDS}


def _write(path, text):
    """Write *text* only when the bytes differ (keeps incremental builds)."""
    path = Path(path)
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def _prune(directory, expected):
    """Remove pages that are no longer generated (stale = an `-W` orphan)."""
    directory = Path(directory)
    if not directory.exists():
        return
    for p in sorted(directory.rglob("*.md")):
        if p not in expected:
            p.unlink()
    for d in sorted((p for p in directory.rglob("*") if p.is_dir()),
                    key=lambda p: len(p.parts), reverse=True):
        if not any(d.iterdir()):
            d.rmdir()


def write_generated(docs_dir):
    """Write the model/backend index and one page per entry under *docs_dir*."""
    records = collect_models()
    root = Path(docs_dir) / "generated"
    (root / "models").mkdir(parents=True, exist_ok=True)
    _write(root / "models_index.md", render_index(records))
    expected = set()
    for kind, name, cls in records:
        page_dir = root / "models" / kind
        page_dir.mkdir(parents=True, exist_ok=True)
        page = page_dir / f"{_slug(name)}.md"
        expected.add(page)
        _write(page, render_page(kind, name, cls))
    _prune(root / "models", expected)       # stale pages must not be orphans
    _write_backends(root)
    return root


def _builder_inited(app):
    write_generated(app.srcdir)


def setup(app):
    app.connect("builder-inited", _builder_inited)
    return {"version": "1.0", "parallel_read_safe": True}

# ---------------------------------------------------------------------------
# backends: the registry is the lookup table (`UNIVERSAL_BACKENDS` +
# `MODEL_BACKENDS`, tags in `backend_tags`)
# ---------------------------------------------------------------------------

def collect_backends():
    """``[(model, name, cls, tags), ...]``; ``model is None`` = universal."""
    from tabpwa.backends.core import (MODEL_BACKENDS, UNIVERSAL_BACKENDS,
                                      backend_tags)

    out = []
    for name in sorted(UNIVERSAL_BACKENDS):
        out.append((None, str(name), UNIVERSAL_BACKENDS[name],
                    tuple(sorted(backend_tags(name, None)))))
    for model in sorted(MODEL_BACKENDS):
        for name in sorted(MODEL_BACKENDS[model]):
            out.append((str(model), str(name), MODEL_BACKENDS[model][name],
                        tuple(sorted(backend_tags(name, model)))))
    return out


def _model_dir(model):
    return "universal" if model is None else _slug(model)


def render_backends_index(records):
    by_model = {}
    for model, name, cls, tags in records:
        by_model.setdefault(model, []).append((name, cls, tags))
    lines = [
        "# Backend index",
        "",
        "Auto-generated from the backend registry (`UNIVERSAL_BACKENDS` + "
        "`MODEL_BACKENDS`); a backend registered later appears here on the "
        "next build.  Do not edit.  The measured per-backend notes are in "
        "[`backends_notes`](../backends_notes.md).",
        "",
        "| model | name | class | module | tags | summary |",
        "|---|---|---|---|---|---|",
    ]
    toctree = ["```{toctree}", ":hidden:"]
    for model in sorted(by_model, key=lambda m: "" if m is None else m):
        for name, cls, tags in by_model[model]:
            link = f"backends/{_model_dir(model)}/{_slug(name)}.md"
            tagtxt = ", ".join(f"`{t}`" for t in tags) or "—"
            lines.append(
                f"| {model if model else '(universal)'} | "
                f"[`{name}`]({link}) | `{cls.__name__}` | "
                f"`{cls.__module__}` | {tagtxt} | {_summary(cls)} |")
            toctree.append(f"backends/{_model_dir(model)}/{_slug(name)}")
    toctree.append("```")
    lines += ["", *toctree]
    return "\n".join(lines) + "\n"


def render_backend_page(model, name, cls, tags):
    body = (
        f"# `{name}`\n\n"
        "| field | value |\n|---|---|\n"
        f"| kind | backend |\n"
        f"| model | {model if model else '(universal)'} |\n"
        f"| class | `{_class_path(cls)}` |\n"
        f"| module | `{cls.__module__}` |\n"
        f"| tags | {', '.join(f'`{t}`' for t in tags) or '—'} |\n"
    )
    doc = _docstring(cls)
    if doc:
        fence = _fence(doc)
        body += f"\n## Documentation\n\n{fence}text\n{doc}\n{fence}\n"
    return body


def _write_backends(root):
    records = collect_backends()
    (root / "backends").mkdir(parents=True, exist_ok=True)
    _write(root / "backends_index.md", render_backends_index(records))
    expected = set()
    for model, name, cls, tags in records:
        page_dir = root / "backends" / _model_dir(model)
        page_dir.mkdir(parents=True, exist_ok=True)
        page = page_dir / f"{_slug(name)}.md"
        expected.add(page)
        _write(page, render_backend_page(model, name, cls, tags))
    _prune(root / "backends", expected)
