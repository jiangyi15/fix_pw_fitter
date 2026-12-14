"""The public plot helper: curves, overlays, save, and refusals."""

import io

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import tabpwa
from tabpwa.particle_model.plotting import (ModelPlot, model_curve,
                                            plot_argand, plot_intensity,
                                            plot_model)


def test_model_curve_defaults_are_finite():
    for name in ("BW", "GS_rho", "Bugg", "Exp", "basis"):
        m, A = model_curve(name)
        assert len(m) == len(A) == 240
        assert np.all(np.isfinite(A)), name


def test_model_curve_params_reach_the_model():
    """*params* is passed to BaseModel.amplitude (it used to be dropped)."""
    m = np.linspace(0.4, 1.0, 20)
    _, a = model_curve("BW", m=m)
    _, b = model_curve("BW", m=m, params={"BW_mass": 1.5})
    assert not np.allclose(a, b)


def test_model_curve_config_from_a_fitter_config():
    """*config* is the particle entry as written in a config file."""
    m = np.linspace(0.4, 1.0, 20)
    _, a = model_curve("BW", m=m, config={"width": 0.4})
    _, b = model_curve("BW", m=m, config={"mass": 0.9, "width": 0.2,
                                          "model": "BW"})
    assert not np.allclose(a, b)
    # a bare entry gets the Fitter's default decay tree (res -> pip pim)
    _, c = model_curve("BWR", m=m, config={"width": 0.1})
    assert np.all(np.isfinite(c))
    whole = {"particle": {"res": {"J": 1, "P": -1, "model": "BWR",
                                  "mass": 0.775, "width": 0.1},
                          "pip": {"J": 0, "P": -1, "mass": 0.13957039},
                          "pim": {"J": 0, "P": -1, "mass": 0.1349768}},
             "decay": {"res": [["pip", "pim"]]}}
    _, d = model_curve("res", m=m, config=whole)
    assert np.allclose(c, d)             # the entry form is the same config


def test_comparison_is_another_call_on_the_same_axes():
    """Different settings: one more call, same (argand, intensity) pair."""
    m = np.linspace(0.4, 1.0, 20)
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plot = ModelPlot.from_axes(ax1, ax2)
    before = set(plt.get_fignums())
    plot_model("BW", m=m, ax=plot, params={"BW_width": 0.05}, label="narrow")
    plot_model("BW", m=m, ax=plot, params={"BW_width": 0.3}, label="wide")
    assert set(plt.get_fignums()) == before          # no new figure
    assert plot.figure.axes == [ax1, ax2]
    assert [t.get_text() for t in ax1.get_legend().get_texts()] == [
        "narrow", "wide"]
    assert [t.get_text() for t in ax2.get_legend().get_texts()] == [
        "narrow", "wide"]
    colours = [line.get_color() for line in ax1.lines[::3]]
    assert len(set(colours)) == 2                    # the cycle advances
    plt.close(fig)


def test_plot_model_returns_the_common_object():
    """The returned ModelPlot is the comparison handle (and unpacks)."""
    m = np.linspace(0.5, 1.1, 40)
    plot = plot_model("BW", m=m, normalize=True)
    assert isinstance(plot, ModelPlot)
    argand, intensity = plot
    assert argand is plot.argand and intensity is plot.intensity
    assert plot.figure.axes == [argand, intensity]
    plot_model("GS_rho", m=m, ax=plot)
    assert [t.get_text() for t in argand.get_legend().get_texts()] == [
        "BW", "GS_rho"]
    assert len(argand.lines) == 6 and len(intensity.lines) == 2
    plt.close(plot.figure)


def test_model_plot_wraps_existing_axes():
    """from_axes is the one place that resolves an existing axes handle."""
    m = np.linspace(0.4, 1.0, 20)
    fig, (ax1, ax2) = plt.subplots(1, 2)
    plot = ModelPlot.from_axes(ax1, ax2)
    assert plot.argand is ax1 and plot.intensity is ax2
    assert plot_model("BW", m=m, ax=plot) is plot
    assert ax1.lines and ax2.lines
    lone_fig, lone = plt.subplots(1, 1)
    wrapped = ModelPlot.from_axes(lone)
    assert wrapped.intensity is not lone
    assert len(lone_fig.axes) == 2
    with pytest.raises(TypeError, match="ModelPlot"):
        plot_model("BW", ax=(ax1, ax2))
    plt.close(fig)
    plt.close(lone_fig)


def test_plot_argand_and_plot_intensity_take_an_ax():
    m = np.linspace(0.5, 1.1, 40)
    fig, (ax1, ax2) = plt.subplots(1, 2)
    assert plot_argand(ax1, "BW", m=m) is ax1
    assert plot_intensity(ax2, "BW", m=m, log=False) is ax2
    assert ax2.get_yscale() == "linear"
    plt.close(fig)


def test_plot_model_save_is_byte_reproducible(tmp_path):
    m = np.linspace(0.4, 1.0, 20)
    first, second = tmp_path / "a.svg", tmp_path / "b.svg"
    plot_model("BW", m=m, save=first, show=False)
    plot_model("BW", m=m, save=second, show=False)
    assert first.read_bytes() == second.read_bytes()
    assert b"Date" not in first.read_bytes()


def test_plot_model_saves_to_a_buffer():
    buffer = io.BytesIO()
    plot_model("BW", save=buffer, show=False)
    assert buffer.getvalue().startswith(b"<?xml")


def test_constant_amplitude_stays_in_frame():
    """The degenerate branch sets the limits AFTER the aspect mode."""
    plot = plot_model("one", config={"mass": 0.775},
                      m=np.linspace(0.5, 1.0, 10))
    (x0, x1), (y0, y1) = plot.argand.get_xlim(), plot.argand.get_ylim()
    assert (x1 - x0) == pytest.approx(1.0)
    assert (y1 - y0) == pytest.approx(1.0)


def test_intensity_axis_logs_on_a_wide_dynamic_range():
    plot = plot_model("RhoOmega2", m=np.linspace(0.60, 0.95, 900))
    assert plot.intensity.get_yscale() == "log"
    plot = plot_model("Bugg")                     # |A|² spans only ~25x
    assert plot.intensity.get_yscale() == "linear"


def test_the_caller_owns_the_figure():
    before = set(plt.get_fignums())
    plot = plot_model("BW")
    assert plot.figure.number in set(plt.get_fignums()) - before
    assert len(plot.figure.axes) == 2
    plt.close(plot.figure)


def test_public_aliases():
    assert tabpwa.ModelPlot is ModelPlot
    assert tabpwa.plot_model is plot_model
    assert tabpwa.model_curve is model_curve
    assert tabpwa.plot_argand is plot_argand
    assert tabpwa.plot_intensity is plot_intensity
