"""Minimal standalone example for the ENTIA-3s2 HF release."""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code"))
import numpy as np
from vwmodel.api import WorldModel

def main():
    world = WorldModel.load(str(HERE / "entia_3s2.pt"))
    ents = [dict(type="static", shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05))]
    for k in range(4):
        ents.append(dict(type="dynamic", shape="box", half=(0.12, 0.12, 0.12),
                         mass=0.5, friction=0.6, restitution=0.2,
                         pos=(0.0, 0.0, 0.25 + 0.25 * k)))
    scene = world.new_scene(ents)
    out = world.rollout(scene, steps=30)  # 1 second at 60 Hz
    print("pos shape:", out["pos"].shape)
    print("final z:", np.round(out["pos"][0, -1, 1:, 2], 3))

if __name__ == "__main__":
    main()
