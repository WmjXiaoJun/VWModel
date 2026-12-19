"""Semantics of the P1 single-axis MuJoCo variation wrappers."""
import numpy as np

from vwmodel.factory import scenes
from vwmodel.factory import variation


def _base(family="collision", seed=200000000):
    return scenes.make_scene(family, seed)


def test_gravity_axes_respect_magnitude_and_direction():
    sp = _base()
    tilt = variation.apply_variation(sp, "gravity_tilt15", np.random.default_rng(1))
    g = np.asarray(tilt.gravity)
    assert np.isclose(np.linalg.norm(g), 9.81, atol=1e-6)
    assert g[2] < 0 and abs(g[0]) + abs(g[1]) > 0.01
    half = variation.apply_variation(sp, "gravity_half", np.random.default_rng(1))
    assert np.allclose(np.asarray(half.gravity), np.asarray(sp.gravity) * 0.5)
    zero = variation.apply_variation(_base("billiards"), "gravity_zero",
                                     np.random.default_rng(1))
    assert zero is not None and not zero.use_gravity
    assert np.allclose(zero.gravity, 0.0)


def test_material_axes_only_touch_the_selected_field():
    sp = _base()
    low = variation.apply_variation(sp, "material_low_friction", np.random.default_rng(2))
    dyn = [e for e in low.entities if e.etype == "dynamic"]
    assert all(0.02 <= e.friction <= 0.10 for e in dyn)
    high = variation.apply_variation(sp, "material_high_restitution", np.random.default_rng(2))
    assert all(0.85 <= e.restitution <= 0.95
               for e in high.entities if e.etype == "dynamic")
    wide = variation.apply_variation(sp, "material_wide_mass", np.random.default_rng(2))
    assert any(e.mass != b.mass for e, b in zip(wide.entities, sp.entities))


def test_action_variants_change_direction_multiplicity_or_scale():
    sp = _base("collision")
    rng = np.random.default_rng(3)
    d3 = variation.apply_variation(sp, "action_3d", rng)
    assert len(d3.actions) == len(sp.actions)
    assert not np.allclose(d3.actions[0].direction, sp.actions[0].direction)
    multi = variation.apply_variation(sp, "action_multi", np.random.default_rng(3))
    assert multi is not None and len(multi.actions) == len(sp.actions) + 1
    assert len({a.eid for a in multi.actions}) == 2
    scale = variation.apply_variation(sp, "action_scale", np.random.default_rng(3))
    assert scale.actions[0].magnitude != sp.actions[0].magnitude


def test_variation_is_deterministic_and_does_not_mutate_source():
    sp = _base("stack")
    before = (sp.gravity, [e.friction for e in sp.entities],
              [a.magnitude for a in sp.actions])
    a = variation.apply_variation(sp, "action_3d", np.random.default_rng(4))
    b = variation.apply_variation(sp, "action_3d", np.random.default_rng(4))
    assert a.actions[0].direction == b.actions[0].direction
    assert before == (sp.gravity, [e.friction for e in sp.entities],
                      [a.magnitude for a in sp.actions])
    assert sp.variant == "ref"
