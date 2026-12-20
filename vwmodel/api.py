"""Stable entry point for using the world model.

Everything else in the package is training/evaluation machinery.  This module
is the contract a caller needs: build a scene from plain python lists, roll the
model forward, read back positions / velocities / contacts.

    from vwmodel.api import WorldModel

    world = WorldModel.load("runs/stage2_s/ckpt_final.pt")
    scene = world.new_scene(entities=[
        dict(type="dynamic", shape="box", half=(0.1, 0.1, 0.1), mass=0.5,
             friction=0.6, restitution=0.2, pos=(0.0, 0.0, 0.1)),
        dict(type="static", shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05)),
    ])
    out = world.rollout(scene, steps=15)
"""
from __future__ import annotations

import numpy as np

from vwmodel import schema
from vwmodel.eval.report import load_model


class WorldModel:
    """Thin, documented wrapper over the trained network + integrator."""

    def __init__(self, model, device: str = "cuda", stride: int = 1):
        self._m = model
        self.device = device
        # A stride-k checkpoint advances k 60 Hz frames per call (dt=k travels
        # in glob[G_DT]).  ENTIA-3 uses stride 1; stride-2 fine-tunes use 2.
        self.stride = int(stride)

    # ------------------------------------------------------------------ load
    @classmethod
    def load(cls, ckpt: str, device: str = "cuda") -> "WorldModel":
        """Load a checkpoint and switch the schema to the version it was trained on."""
        import torch
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        w = ck["model"].get("entity_in.0.weight")
        if w is not None:
            # input = static + rot6(6) + pos(3) + lin(3) + ang(3) + action(6)
            static_dim = int(w.shape[1]) - 6 - 3 - 3 - 3 - 6
            schema.activate("1.1" if static_dim >= 15 else "1.0")
        stride = int(ck.get("cfg", {}).get("stride", 1))
        del ck
        return cls(load_model(ckpt, device), device, stride)

    # ----------------------------------------------------------------- scene
    def new_scene(self, entities: list[dict]) -> dict:
        """Pack entities into the batch the model expects.

        Each entity takes: type (dynamic|static|kinematic), half (m), pos (m),
        and optionally mass (kg), friction, restitution, quat (w,x,y,z),
        linvel (m/s), angvel (rad/s).
        """
        import torch

        n = len(entities)
        static = np.zeros((1, n, schema.STATIC_DIM), np.float32)
        pos = np.zeros((1, n, 3), np.float32)
        quat = np.zeros((1, n, 4), np.float32)
        quat[..., 0] = 1.0
        lin = np.zeros((1, n, 3), np.float32)
        ang = np.zeros((1, n, 3), np.float32)
        for i, e in enumerate(entities):
            static[0, i] = schema.build_static(
                mass=float(e.get("mass", 1.0)),
                friction=float(e.get("friction", 0.6)),
                restitution=float(e.get("restitution", 0.2)),
                lin_damp=float(e.get("lin_damp", 0.0)),
                ang_damp=float(e.get("ang_damp", 0.0)),
                etype=str(e.get("type", "dynamic")),
                half=tuple(e["half"]),
                shape=str(e.get("shape", "box")),
            )
            pos[0, i] = e.get("pos", (0, 0, 0))
            if e.get("quat") is not None:
                quat[0, i] = e["quat"]
            if e.get("linvel") is not None:
                lin[0, i] = e["linvel"]
            if e.get("angvel") is not None:
                ang[0, i] = e["angvel"]
        glob = np.zeros((1, schema.GLOB_DIM), np.float32)
        glob[0, schema.G_DT] = float(self.stride)
        glob[0, schema.G_GRAVITY] = 1.0
        glob[0, schema.G_USE_GRAVITY] = 1.0

        def to(a):
            return torch.from_numpy(a).to(self.device)

        return {
            "static": to(static), "pos": to(pos), "quat": to(quat),
            "linvel": to(lin), "angvel": to(ang), "glob": to(glob),
            "entity_mask": to(np.ones((1, n), bool)),
        }

    # --------------------------------------------------------------- rollout
    def rollout(self, scene: dict, actions=None, steps: int = 15) -> dict:
        """Roll forward steps model steps (= steps * stride 60 Hz frames).

        actions: float array [steps, n, 6] of force (N) and torque (N m) applied
        to each entity during that step, or None for no external action.
        """
        import torch

        batch = dict(scene)
        n_entities = batch["pos"].shape[1]
        # the model's rollout indexes [B, t, N, *]; expand the initial frame
        for k in ("pos", "quat", "linvel", "angvel"):
            batch[k] = batch[k].unsqueeze(1).expand(-1, steps + 1, -1, -1).contiguous()
        batch["glob"] = batch["glob"].unsqueeze(1).expand(-1, steps + 1, -1).contiguous()
        if actions is None:
            actions = np.zeros((steps, n_entities, schema.ACTION_DIM), np.float32)
        actions = np.asarray(actions, np.float32)
        batch["action"] = torch.from_numpy(actions[None]).to(self.device)
        batch["time_mask"] = torch.ones((1, steps + 1), dtype=torch.bool,
                                        device=self.device)
        with torch.no_grad():
            out = self._m.rollout(batch, steps, teacher_prob=0.0)
        return {k: v.cpu().numpy() for k, v in out.items()}

DEFAULT_CLASS_CLASSES = ("glass_cup_small", "glass_cup_medium", "glass_cup_large",
                          "book", "brick", "plastic_cup")


class RoutedWorldModel:
    """Class-aware router: base model for general/ball scenes, specialist otherwise.

    `general` is the best general model (best_v12); `class_model` is a
    class-conditioned specialist (e.g. runs/class_stageB/ckpt_final.pt or a
    class-LoRA merged checkpoint).  With the default ball_classes, basketball
    and soccer are routed to the general model because the class pilot did not
    improve those two classes (see runs/LORA_2026-12-20.md).

        r = RoutedWorldModel.load(
            "runs/loop/best_v12/ckpt_final.pt",
            "runs/class_stageB/ckpt_final.pt")
        out = r.rollout(scene, steps=30, class_name="glass_cup_small")

    class_name is the semantic label (e.g. from YOLO, auxiliary demo only);
    pass None/unknown for the general model.  The returned scene tensors are
    unchanged (schema 1.1); only which checkpoint runs the rollout is chosen.
    """

    def __init__(self, general: "WorldModel", class_model: "WorldModel",
                 ball_classes=("basketball", "soccer_ball"),
                 class_classes=DEFAULT_CLASS_CLASSES):
        self.general = general
        self.class_model = class_model
        self.ball_classes = frozenset(ball_classes)
        self.class_classes = frozenset(class_classes)

    @classmethod
    def load(cls, general_ckpt: str, class_ckpt: str, device: str = "cuda",
             ball_classes=("basketball", "soccer_ball"),
             class_classes=DEFAULT_CLASS_CLASSES):
        return cls(WorldModel.load(general_ckpt, device),
                   WorldModel.load(class_ckpt, device), ball_classes,
                   class_classes)

    def new_scene(self, entities: list[dict]) -> dict:
        return self.general.new_scene(entities)

    def rollout(self, scene: dict, actions=None, steps: int = 15,
                class_name: str | None = None) -> dict:
        m = self.class_model if class_name in self.class_classes else self.general
        return m.rollout(scene, actions=actions, steps=steps)


def example() -> None:
    """Smoke test: build a scene, roll it for one second, print where things land.

    Kept deliberately close to the training distribution (a pile of eight boxes
    dropped onto the floor).  Out-of-distribution behaviour is not guaranteed;
    see runs/VERIFICATION.md for the verified scope and known boundaries.
    """
    rng = np.random.default_rng(0)
    ents = [dict(type="static", shape="box", half=(2.0, 2.0, 0.05),
                 pos=(0.0, 0.0, -0.05))]
    for k in range(8):
        h = float(rng.uniform(0.08, 0.14))
        ents.append(dict(
            type="dynamic", shape="box", half=(h, h, h),
            mass=float(rng.uniform(0.2, 2.0)), friction=0.5, restitution=0.2,
            pos=(float(rng.uniform(-0.4, 0.4)), float(rng.uniform(-0.4, 0.4)),
                 0.4 + 0.25 * k),
        ))
    world = WorldModel.load("runs/loop/best_v12/ckpt_final.pt")   # stride=2
    scene = world.new_scene(ents)
    steps = 60 // world.stride          # 60 physical frames = 1 s
    out = world.rollout(scene, steps=steps)
    pos = out["pos"][0]
    print("entities:", len(ents) - 1, " dynamic + 1 ground")
    print("one rollout step =", world.stride, "frame(s) =",
          round(world.stride / 60.0, 5), "s")
    print("final z of the 8 boxes :", np.round(pos[-1, 1:, 2], 3))
    print("mean speed at 1 s (m/s):",
          round(float(np.linalg.norm(out["linvel"][0][-1, 1:], axis=-1).mean()), 4))


if __name__ == "__main__":
    example()
