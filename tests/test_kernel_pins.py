"""Every working kernel source is pinned by digest.

``AGENTS.md`` "Kernel policy": a kernel that works is IMMUTABLE — a change is a
new case-1 copy, never an edit.  This table pins EVERY kernel source under
``cuda/*.cu`` and ``cpu/*.c``, so an in-place edit to ``kernels_v4_pwa.cu`` (the
default ``pwa`` backend), ``kernels_v3*`` (behind ``integrated``),
``kernels_v4_pwa_cache.cu``, any ``kernels_v5_*`` or any ``cpu/*.c`` fails here
instead of being caught only by whoever runs the numeric suite on a GPU box.
``tests/_flat_isolation.py`` keeps its own case-1 table (the copies, their
parents and their own ``.so``) and proves each copy is standalone; this table is
the global pin and cross-checks that the two agree.

If this fails, a kernel source changed.  Make a case-1 copy instead.  If the
kernel was BROKEN and you repaired it (policy section 2), update ``DIGESTS`` in
the same commit — that deliberate table change is what the pin buys.
"""
import hashlib
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1] / "src" / "tabpwa"

DIGESTS = {
    "cuda/kernels_flat_cache_pwa_gen.cu":
        "2fca210d25c99a0908fe32f09270457377abea9704836c457227ec748f84eca5",
    "cuda/kernels_flat_pwa_gen.cu":
        "932537019c9c440cd2aeb9571a8789e19e7e91f5ec2ac27058b5b44300bd205e",
    "cuda/kernels_flat_pwa_gen2.cu":
        "137391316d581f33ed9e9526bb33c596454716eb73e8c668852eeca5681bfe6f",
    "cuda/kernels_flat_pwa_gen_1bw.cu":
        "7d89367e8bb2fd0913f6d8e9eac43d49ef7c4c8a69b1f28bdfb5acfcc07cc5ba",
    "cuda/kernels_flat_pwa_gen_ampcache.cu":
        "ca9b486141dd5b0c7545255556d4ff61c7b9a2b899b13fc227a789b19a8f9297",
    "cuda/kernels_flat_pwa_gen_ampcache32.cu":
        "bbc75ef510c24526794bce7bbeac5e66522f0846b945533c53d3d4288dfe58a7",
    "cuda/kernels_flat_pwa_gen_fslot.cu":
        "9439109829826849ef16ecda1fc6665d5ba0b8f3531bd8a2594e025752d92595",
    "cuda/kernels_flat_pwa_gen_s0c.cu":
        "93eb5f8b58bf84420d394c8f98158499d8e00c1fcda36e0fa43b8e668c99add5",
    "cuda/kernels_flat_pwa_gen_s0c2.cu":
        "759952f30ab7c26da0aa9e1e386a38db43195240a49e1ffcb2430dc22d674e73",
    "cuda/kernels_flat_pwa_gen_s0e.cu":
        "29ecf5b37490240877b11d464de8df84b7dd95c62ff0999bac3ebea761d5c34e",
    "cuda/kernels_flat_pwa_gen_s0e2.cu":
        "8043687a357c70ad053c35d0172e397d409feca14f82e55007593750029baa5e",
    "cuda/kernels_flat_pwa_gen_s0e3.cu":
        "479d967a5fc55412d82081019bbccaa44405e01b7dbf4ed904862b4a98007796",
    "cuda/kernels_flat_pwa_gen_s0e4.cu":
        "89f7be0181ec9c56461ae568b8ead6d9bbcd88550fd4f474e3817df1751aa22a",
    "cuda/kernels_flat_pwa_gen_s0e5.cu":
        "0a7e20c4d1133e984c89276ba8168157bc1f7bd72507976ca284e93a22b704d1",
    "cuda/kernels_flat_pwa_gen_s0f.cu":
        "f8e757b06387df98a962211b64c7ac5e155f40069a225bbdf6a4b078655a8e14",
    "cuda/kernels_flat_pwa_gen_s0g.cu":
        "9902b65cc19bc50552fa30af17174ee1f6540f209ed95a6ec16e4b0b13164d2b",
    "cuda/kernels_polarised.cu":
        "5f7ee8dee511688f6348377a689dd69fb7ebe01033b5012453eec317f7cdf8d4",
    "cuda/kernels_v2.cu":
        "bab43902ea6290b8fd832e579f45739472f2f1705de3b4f93e672dfe24785dcc",
    "cuda/kernels_v2_f32.cu":
        "d3dbc8725ca7ce3ced3aed897c13b293d0bf87c0edef6d612857d4b08185f5f8",
    "cuda/kernels_v3.cu":
        "e8b9ed2f8e41ad56aaa5fdcc881112e02ca2e7032856fe9ce04034b26e2b27d1",
    "cuda/kernels_v3_ampcache.cu":
        "40e1aabadb66d027fabe2d327932dea81b0000c7d32f3bd5d00c46fcc5f44023",
    "cuda/kernels_v3_cache.cu":
        "a46f502b3f93d5c574dc93430a4a42b39f4c10c7578c88646db9ebddf507f6cf",
    "cuda/kernels_v3_f32.cu":
        "e2dc046104f5f3580b53ef3dbcdd268c9027b490768130803d7528b9b3844b8f",
    "cuda/kernels_v3_mixed.cu":
        "53dbdbe66d2fbe9711add0c9325a16bfb1bc6fdd159f04571adcfd461b6da2a0",
    "cuda/kernels_v3_sparse.cu":
        "576635ecaf0a8f7baf050fd735febfc005d0332f9d548b204e19afea120fa818",
    "cuda/kernels_v4_pwa.cu":
        "4a9370d906a2dbeae4700d785384500e6146ce8b88cb9396ba563a0cc37862c2",
    "cuda/kernels_v4_pwa_1bw.cu":
        "cb9b756ea12170fe21e60301b4c586b75b7ad1acf83c2412946dc456757e4817",
    "cuda/kernels_v4_pwa_cache.cu":
        "6fc1bba2eb163e1b893cc37d739add5f0d00ac82a6db6308ea8162c294df4871",
    "cuda/kernels_v4_pwa_cache32.cu":
        "bf58ee7d295ed7eee368fd38e6f7e17678f6178c5fa3a0e54c8f7b4beab14dd2",
    "cuda/kernels_v4_pwa_s0.cu":
        "0b1bc542244c23878b0acc53ddd4ce03cade0f84d7ffc17c2955fc32cdc839a9",
    "cuda/kernels_v4_pwa_s0b.cu":
        "3fbf2d26144871257dcb172f0f9db67a0a6dc69a0c45f28c27bb13fece957892",
    "cuda/kernels_v4_pwa_s0c.cu":
        "41b9b2788e350fc86f6332db8d86821e743235754921bff4f4a4b7db62b502ac",
    "cuda/kernels_v4_pwa_s0d.cu":
        "daa82a6dee4df2bdfa505e1d47b7defee983a6319ddc90ea965a4f564274b089",
    "cuda/kernels_v4_pwa_s0e.cu":
        "8a4bde07b800579cc24f851f725d5bfab50af25f8af41299705e88cc41826170",
    "cuda/kernels_v5_pwa.cu":
        "29fae3feac50857e9f789407af9bf462d7fb451e35caad3c287f4af5f1bd5083",
    "cuda/kernels_v5_pwa_s0.cu":
        "82b892584e63d8f05aa667d1d09063768738af45be5d85e9a8412cbf89d5485f",
    "cuda/kernels_v5_pwa_s0c.cu":
        "199bfea72b1d5815f805e1216689ca3e0b8e958321616b18d28206f61503f1a4",
    "cuda/kernels_v5_pwa_s0cw.cu":
        "f83e4a1a3cf5909983112d7e71928847f052441e28cf496f1c7165a7d9ef615a",
    "cuda/kernels_v5_pwa_s0d.cu":
        "2bc356d69e80a0fc796e234a4233daf4257a5931ce696fe619c3590a43239cab",
    "cuda/kernels_v5_pwa_s0e.cu":
        "642242a0c7910776ca27014937be77d722a722a1feee2a3b1b3260228ad8781c",
    "cpu/kernels_cpu_kin.c":
        "47e4b9ec0b7840773a93ad09f885b334ac8d65189a2c20d57e39bbf9d3759198",
    "cpu/kernels_cpu_flat_pwa_gen.c":
        "b2bcd6650e959c3a18b82a3aa001c1ca7b9e799f20a7ca184337caccfd1b8896",
    "cpu/kernels_cpu_flat_pwa_gen_cached.c":
        "4dcb63ae8fbe8ed88e6bbdf40481a292c4ac4ef7b08e845e40cc7817add163aa",
    "cpu/kernels_cpu_flat_pwa_gen_cached2.c":
        "f32e779a00c9d46606b9231407dde8a23a88cf70b4babce0d6a7fe17975c9b25",
    "cpu/kernels_cpu_pwa_s0c.c":
        "062c4837b49af1b62447a04088ea2221c201a8d6a0d9b851dac62ff8b8649481",
    "cpu/kernels_cpu_pwa_v5.c":
        "b7c5d85d101ebb6dd0d812ced33a710f141fb1c820c34bb757b152838fc1918b",
    "cpu/kernels_cpu_v3.c":
        "4f1c0eeb93d95c21e5690726e9311810503087247e6992aab63a92e1f2f8a57b",
}


def _sources():
    # The pin glob is deliberately BROADER than the builder's `kernels_*.cu`
    # selection: a source named differently is still pinned (the builder's own
    # list is what runs).  `cpu/archive/*.c` is deliberately excluded — it is
    # neither built nor registered.
    return sorted(ROOT.glob("cuda/*.cu")) + sorted(ROOT.glob("cpu/*.c"))


def test_the_table_covers_every_kernel_source():
    """A new (or deleted) source must appear in DIGESTS in the same commit."""
    on_disk = {f.relative_to(ROOT).as_posix() for f in _sources()}
    assert on_disk == set(DIGESTS), (
        f"unpinned: {sorted(on_disk - set(DIGESTS))}; "
        f"missing from disk: {sorted(set(DIGESTS) - on_disk)}")


@pytest.mark.parametrize("name", sorted(DIGESTS))
def test_the_kernel_source_is_unchanged(name):
    """A working kernel is immutable: an edit is a NEW copy, not a change."""
    got = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    assert got == DIGESTS[name], (
        f"{name} was edited in place (the kernel policy forbids it).  Make a "
        f"case-1 copy; if you repaired a BROKEN kernel, update DIGESTS in this "
        f"commit.")


def test_the_flat_family_pins_do_not_disagree():
    """One digest per source: the flat contract's table and this one must agree."""
    from _flat_isolation import SOURCE_SHA256

    for name, digest in SOURCE_SHA256.items():
        # the flat table keys by basename; find which directory holds it
        matches = [k for k in (f"cuda/{name}", f"cpu/{name}") if k in DIGESTS]
        assert matches, (
            f"_flat_isolation pins {name}, which this table does not hold "
            f"under cuda/ or cpu/ — one of the two is stale")
        assert len(matches) == 1, (
            f"{name} is in DIGESTS under BOTH {matches}; a source has one home")
        key = matches[0]
        assert DIGESTS[key] == digest, (
            f"{key}: _flat_isolation says {digest}, this table says "
            f"{DIGESTS[key]} — one of the two is stale")
