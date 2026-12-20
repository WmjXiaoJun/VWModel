"""Class router selects the general checkpoint for balls/unknown and specialist otherwise."""
from vwmodel.api import RoutedWorldModel


class Dummy:
    def __init__(self, tag):
        self.tag = tag

    def new_scene(self, entities):
        return {"tag": self.tag}

    def rollout(self, scene, actions=None, steps=15):
        return {"which": self.tag, "steps": steps}


def test_routed_world_model_switches_by_class():
    r = RoutedWorldModel(Dummy("base"), Dummy("specialist"))
    assert r.new_scene([])["tag"] == "base"
    assert r.rollout({}, steps=3)["which"] == "base"
    assert r.rollout({}, steps=3, class_name="basketball")["which"] == "base"
    assert r.rollout({}, steps=3, class_name="soccer_ball")["which"] == "base"
    assert r.rollout({}, steps=3, class_name="glass_cup_small")["which"] == "specialist"
    assert r.rollout({}, steps=3, class_name="unknown")["which"] == "base"
