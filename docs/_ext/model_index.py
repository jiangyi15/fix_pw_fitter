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

import os
import re
import tempfile
import warnings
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
    doc = _docstring(cls)
    if not doc:
        return "—"
    first = re.sub(r"`+", "", doc.splitlines()[0]).strip().rstrip("\\")
    first = re.sub(r"\s+", " ", first).replace("|", r"\|")
    return first or "—"


def _fence(text):
    """A backtick fence longer than any run inside *text* (at least 4)."""
    runs = [len(r) for r in re.findall(r"`+", text)]
    return "`" * max(4, (max(runs) + 1) if runs else 4)


_SCRIPT_MARKER = ".. plot-script::"


def _plot_script(cls):
    """The python script from the class docstring's ``.. plot-script::``."""
    import textwrap

    doc = cls.__doc__ or ""
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if line.strip() != _SCRIPT_MARKER:
            continue
        base = len(line) - len(line.lstrip())
        body = []
        for nxt in lines[i + 1:]:
            if nxt.strip() and len(nxt) - len(nxt.lstrip()) <= base:
                break
            body.append(nxt)
        script = textwrap.dedent("\n".join(body)).strip()
        return script or None
    return None


def _strip_script_block(doc):
    """The docstring without its ``.. plot-script::`` section."""
    lines = doc.splitlines()
    for i, line in enumerate(lines):
        if line.strip() != _SCRIPT_MARKER:
            continue
        base = len(line) - len(line.lstrip())
        j = i + 1
        while j < len(lines) and (not lines[j].strip()
                                  or len(lines[j]) - len(lines[j].lstrip()) > base):
            j += 1
        return "\n".join(lines[:i] + lines[j:]).strip()
    return doc


#: RST Python-domain roles.  With no intersphinx/autodoc targets they would
#: render as dead cross-references, so the pages show them as plain code.
_ROLE = re.compile(r":(?:class|func|meth|attr|mod|data|const):`~?([^`]+)`")


def _docstring(cls):
    doc = _strip_script_block((cls.__doc__ or "").strip())
    return _ROLE.sub(lambda m: f"``{m.group(1)}``", doc)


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
    body += "\n## Documentation\n\n"
    if doc:
        # The docstrings are RST: render them, so `.. math::`, roles and lists
        # are real nodes instead of a verbatim fence.
        fence = _fence(doc)          # longer than any backtick run inside
        body += f"{fence}{{eval-rst}}\n{doc}\n{fence}\n"
    if kind == "particle":
        script = _plot_script(cls)
        if script is None:
            body += ("\nNo default plot: this model's documentation has no "
                     "``.. plot-script::`` block.\n")
        else:
            body += ("\n### Plot\n\n"
                     f":::{{figure}} ../../argand/{_slug(name)}.svg\n"
                     f":alt: Argand and intensity of {name}\n"
                     ":width: 100%\n\n"
                     f"Argand (``Re A`` vs ``Im A``) and intensity ``|A|²`` "
                     f"of ``{name}``; the circles mark the low-mass end, the "
                     "squares the high-mass end.\n:::\n")
            body += ("\n### Plot script\n\n```python\n"
                     f"{script}\n```\n")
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


def write_generated(docs_dir, plots=True):
    """Write the model/backend index and one page per entry under *docs_dir*.

    *plots* also runs each model's own docstring plot script (slow).
    """
    records = collect_models()
    root = Path(docs_dir) / "generated"
    (root / "models").mkdir(parents=True, exist_ok=True)
    if plots:
        _write_argand(root, records)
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
        "[`backends_notes`](../guides/backends_notes.md).",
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
        body += f"\n## Documentation\n\n{fence}{{eval-rst}}\n{doc}\n{fence}\n"
    return body


def _write_argand(root, records):
    """Run each model's ``.. plot-script::`` (deterministic SVG bytes)."""
    import io

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from tabpwa.particle_model.plotting import ModelPlot

    out = root / "argand"
    out.mkdir(parents=True, exist_ok=True)
    written = set()
    for kind, name, cls in records:
        if kind != "particle":
            continue
        script = _plot_script(cls)
        if script is None:
            continue
        namespace = {"__name__": f"plot_{_slug(name)}"}
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as workdir:
            os.chdir(workdir)            # a script may write a table file
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exec(compile(script, f"<plot {name}>", "exec"), namespace)
            finally:
                os.chdir(here)
        plot = namespace.get("ax")
        if not isinstance(plot, ModelPlot):
            raise TypeError(f"{name}: the plot script must leave its axes in "
                            f"`ax` (a ModelPlot from tabpwa.plot_model)")
        fig = plot.figure
        fig.tight_layout()
        buffer = io.BytesIO()
        with matplotlib.rc_context({"svg.hashsalt": "tabpwa"}):
            fig.savefig(buffer, format="svg", metadata={"Date": None})
        plt.close(fig)
        path = out / f"{_slug(name)}.svg"
        _write(path, buffer.getvalue().decode("utf-8"))
        written.add(path)
    for stale in sorted(out.glob("*.svg")):
        if stale not in written:
            stale.unlink()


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
