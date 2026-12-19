"""Class-conditioned scene builder built on configs/physics_priors.json."""
import numpy as np

from vwmodel.factory import class_scenes


def test_class_scene_labels_geometry_and_ranges():
    sp, info = class_scenes.build_class_scene(
        "basketball", "floor_wood", "drop", 300000000)
    assert sp.family == "class_basketball"
    assert len(sp.entities) == 2 and info["class_name"] == "basketball"
    dyn = [e for e in sp.entities if e.etype == "dynamic"][0]
    assert dyn.shape == "sphere"
    assert 0.1192 <= dyn.half[0] <= 0.1241
    assert 0.567 <= dyn.mass <= 0.65
    assert 0.45 <= dyn.friction <= 0.8
    assert 0.7478 <= dyn.restitution <= 0.8169
    assert info["drop_height"] > 0 and dyn.pos[2] > 3 * dyn.half[2]


def test_table_scene_has_ground_and_object_above_tabletop():
    sp, info = class_scenes.build_class_scene(
        "glass_cup_medium", "table_wood", "slide", 300000123)
    assert len(sp.entities) == 3
    assert [e.etype for e in sp.entities] == ["static", "static", "dynamic"]
    table = sp.entities[1]
    obj = sp.entities[2]
    assert table.name == "table"
    assert obj.eid == 2
    assert sp.actions and sp.actions[0].eid == obj.eid
    assert obj.pos[2] > table.pos[2] + table.half[2]
    assert 0.16 <= obj.mass <= 0.42
    assert info["surface_material"] == "wood"


def test_class_scene_is_deterministic():
    a, ia = class_scenes.build_class_scene("soccer_ball", "floor_grass", "drop", 300000010)
    b, ib = class_scenes.build_class_scene("soccer_ball", "floor_grass", "drop", 300000010)
    assert a.entities[1].mass == b.entities[1].mass
    assert a.entities[1].pos == b.entities[1].pos
    assert ia == ib
