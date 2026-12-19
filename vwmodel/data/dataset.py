"""Windowed dataset over sharded trajectories."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vwmodel import schema

SPLIT_SEED = 20261109


class ShardDataset:
    """Random windows of length window+1 frames.

    Batch contract (design doc 6.2):
        pos/quat/linvel/angvel [W, N, :], action [W, N, 6], glob [W, 7],
        static [N, 14], entity_mask [N], time_mask [W]
    """

    def __init__(self, root: str, window: int = 16, split: str = "train",
                 split_frac=(0.9, 0.05), max_open: int = 64, eager: bool = True,
                 stride: int = 1, rest_start_p: float = 0.0):
        self.root = Path(root)
        # share of sampled windows that start at frame 0 (bodies at rest)
        self.rest_start_p = float(rest_start_p)
        self._push_ids: list[int] | None = None
        man = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        # A shard manifest is the authoritative schema for the tensors it
        # contains.  Activate it before any code can allocate static features;
        # this keeps training/eval CLIs working without an env variable.
        if man.get("schema_version"):
            schema.activate(str(man["schema_version"]))
        self.window = int(window)
        self.stride = int(stride)
        self.manifest = man
        n = man["n_episodes"]
        self._episodes = man["episodes"]
        # Split by a STABLE hash of the episode identity, not by a permutation of
        # indices: a permutation reshuffles every time the corpus grows, which
        # silently moves episodes between train and val and makes any cross-run
        # comparison meaningless.  Episodes are stored grouped by family, so the
        # hash also keeps val mixed across families.
        import zlib
        buckets = np.empty(n, np.int64)
        for i in range(n):
            ep = self._episodes[i]
            key = "%s:%s" % (ep.get("family", ""), ep.get("seed", i))
            buckets[i] = zlib.crc32(key.encode()) % 100
        val_lo = int(split_frac[0] * 100)
        val_hi = int((split_frac[0] + split_frac[1]) * 100)
        if split == "train":
            self._ids = [i for i in range(n) if buckets[i] < val_lo]
        elif split == "val":
            self._ids = [i for i in range(n) if val_lo <= buckets[i] < val_hi]
        elif split == "full":
            self._ids = list(range(n))
        else:
            self._ids = [i for i in range(n) if buckets[i] >= val_hi]
        self._ids = sorted(self._ids)
        self._shards = man["shards"]
        self._cache = {}
        self._max_open = max_open
        self._rng = np.random.default_rng(0)
        stats = json.loads((self.root / "stats.json").read_text(encoding="utf-8"))
        self.mu = np.asarray(stats["mu"], np.float32)
        self.sigma = np.asarray(stats["sigma"], np.float32)
        # scale of a *per-step displacement*; the position loss must be measured
        # against this, not against the 1.5 m spread of absolute positions
        self.sigma_pos_inc = float(stats.get("sigma_pos_inc", 0.01))
        if eager:
            # 19 shards x 80 MB thrash an LRU cache; hold them all (float32, ~3 GB)
            for k in range(len(self._shards)):
                self._shard(k)

    def _push_index(self) -> list[int]:
        """Positions in _ids whose episode applies a non-zero external force."""
        if self._push_ids is None:
            idx = []
            for pos, i in enumerate(self._ids):
                ep = self._episodes[i]
                sh = self._shard(ep["shard"])
                a = np.abs(np.asarray(sh["action"][ep["index"]])).max()
                if a > 0.5:
                    idx.append(pos)
            self._push_ids = idx
        return self._push_ids

    def __len__(self) -> int:
        return len(self._ids)

    def _shard(self, idx: int):
        f = self._cache.get(idx)
        if f is None:
            if len(self._cache) >= self._max_open:
                self._cache.popitem()
            # fully materialise the shard: mmap random reads on a synced folder
            # dominate the step time (measured ~40 ms per episode slice).
            with np.load(self.root / self._shards[idx]["file"], allow_pickle=False) as d:
                f = {}
                for k in d.files:
                    arr = np.asarray(d[k])
                    if arr.dtype == np.float16:
                        arr = arr.astype(np.float32)     # convert once, not per sample
                    f[k] = arr
            self._cache[idx] = f
        return f

    def __getitem__(self, i: int):
        return self.sample(i, self.window, self.stride)

    def sample(self, i: int, window: int, stride: int | None = None,
               start: int | None = None):
        """stride=2 trains a model that advances 2 physics frames per call.

        The effective dt travels in glob[G_DT] (= dt * 60), so the integrator and
        the loss need no special case; only the sample spacing changes.

        stride defaults to the dataset's configured stride.  The old default of
        1 silently trained every --stride>1 run on adjacent frames while its
        validation used strided frames, invalidating those experiments.
        """
        if stride is None:
            stride = self.stride
        ep = self._episodes[self._ids[i]]
        sh = self._shard(ep["shard"])
        j = ep["index"]
        t_len = int(np.asarray(sh["time_mask"][j]).sum())
        span = (window + 1) * stride
        if start is not None:
            # Explicit frame start, used by the frozen benchmark to pin the
            # exact time window across processes and runs.
            max_start = max(0, t_len - 1 - window * stride)
            start = min(max(int(start), 0), max_start)
            steps = window + 1
        elif t_len <= span:
            start, steps = 0, max(1, (t_len - 1) // stride + 1)
        elif self._rng.random() < self.rest_start_p:
            # A window that begins at rest is where a push has to *start* motion.
            # Bias these towards episodes that actually contain a force, otherwise
            # the model only learns "at rest -> stays at rest".
            push = self._push_index()
            if push:
                i = push[int(self._rng.integers(0, len(push)))]
                ep = self._episodes[self._ids[i]]
                sh = self._shard(ep["shard"])
                j = ep["index"]
            start, steps = 0, window + 1
        else:
            start = int(self._rng.integers(0, t_len - span + 1))
            steps = window + 1
        sl = slice(start, start + (steps - 1) * stride + 1, stride)
        return {
            "pos": sh["pos"][j, sl].astype(np.float32),
            "quat": sh["quat"][j, sl].astype(np.float32),
            "linvel": sh["linvel"][j, sl].astype(np.float32),
            "angvel": sh["angvel"][j, sl].astype(np.float32),
            "action": sh["action"][j, sl].astype(np.float32),
            "glob": _rescale_dt(sh["glob"][j, sl].astype(np.float32), stride),
            "static": sh["static"][j].astype(np.float32),
            "entity_mask": sh["entity_mask"][j].astype(bool),
            "time_mask": sh["time_mask"][j, sl].astype(bool),
        }

    def normaliser(self) -> schema.Normaliser:
        return schema.Normaliser(mu=self.mu, sigma=self.sigma)


def _rescale_dt(glob: np.ndarray, stride: int) -> np.ndarray:
    """glob[G_DT] is stored as dt*60 for 60 Hz; a stride-k sample advances k frames."""
    if stride != 1:
        glob = glob.copy()
        glob[..., schema.G_DT] = glob[..., schema.G_DT] * stride
    return glob


def collate(samples, to_torch: bool = True):
    out = {}
    for k in samples[0]:
        out[k] = np.stack([s[k] for s in samples])
    if not to_torch:
        return out
    import torch

    return {k: torch.from_numpy(v) for k, v in out.items()}
