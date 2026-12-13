import json
from pathlib import Path

import numpy as np

TAG_NAMES = ["primary", "scatter", "brems", "fluo", "other"]


class XenaDataset:
    def __init__(self, path):
        import h5py
        self.path = Path(path)
        self.h5 = h5py.File(self.path, "r")
        self.meta = json.loads(self.h5.attrs["meta"])

    def close(self):
        self.h5.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()

    @property
    def y(self):
        return self.h5["y"][...]

    @property
    def i0(self):
        return self.h5["I0"][...]

    @property
    def dark(self):
        return self.h5["dark"][...]

    def y_tag(self, tag="primary"):
        return self.h5["y"][..., TAG_NAMES.index(tag)]

    def sinogram(self, bin_idx=None, tag="total"):
        y = self.h5["y"][...]
        if tag != "total":
            y = y[..., TAG_NAMES.index(tag)]
        else:
            y = y.sum(axis=-1)
        if bin_idx is None:
            return y.sum(axis=1).sum(axis=-1 if tag == "total" else -1)
        return y[..., bin_idx].sum(axis=1)

    def image(self, view, bin_idx=None, tag="total"):
        y = self.h5["y"][view]
        if tag != "total":
            y = y[..., TAG_NAMES.index(tag)]
        else:
            y = y.sum(axis=-1)
        if bin_idx is None:
            return y.sum(axis=-1)
        return y[..., bin_idx]

    def transmission(self, view, bin_idx=None, tag="primary"):
        y = self.image(view, bin_idx, tag).astype(float)
        i0 = self.i0.sum(axis=-1) if tag == "total" else self.i0[..., TAG_NAMES.index(tag)]
        if bin_idx is not None:
            i0 = i0[..., bin_idx]
        else:
            i0 = i0.sum(axis=-1)
        i0 = np.maximum(i0, 1e-9)
        return -np.log(np.maximum(y, 0.5) / i0)

    @property
    def n_views(self):
        return self.h5["y"].shape[0]

    @property
    def shape(self):
        return self.h5["y"].shape

    @property
    def hits(self):
        if "hits" in self.h5:
            return self.h5["hits"][...]
        return None

    @property
    def n_events_per_view(self):
        return self.h5["n_events_per_view"][...]

    @property
    def geometry(self):
        return self.h5["geometry"]

    @property
    def gt(self):
        return self.h5["gt"]

    def realize(self, exposure_time_s=None, source_rate=None, seed=0,
                apply_dark=True):
        from .noise import realize as _realize
        m = self.meta
        t = exposure_time_s or m["exposure_time_s"]
        rate = source_rate or m["source_rate_per_s"]
        rng = np.random.default_rng(seed)
        npv = self.n_events_per_view
        if npv.ndim == 0:
            npv = np.full(self.n_views, int(npv))
        ys, i0s = [], []
        for v in range(self.n_views):
            yv, i0v = _realize(self.h5["y"][v], self.i0,
                               int(npv[v] if npv[v] > 0 else 1), t, rate,
                               dark=self.dark if apply_dark else None, rng=rng)
            ys.append(yv)
            i0s.append(i0v)
        return np.stack(ys), np.stack(i0s)

    def summary(self):
        y = self.y
        tot = y.sum()
        per_tag = y.sum(axis=(0, 1, 2, 3))
        s = f"views={y.shape[0]}  panel=({y.shape[1]}x{y.shape[2]})  bins={y.shape[3]}\n"
        s += f"total counts: {tot}\n"
        for name, c in zip(TAG_NAMES, per_tag):
            s += f"  {name:8s}: {c:12d}  ({100.0 * c / max(tot, 1):5.2f}%)\n"
        return s
