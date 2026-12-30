"""PatchCore anomaly detection (Roth et al., CVPR 2022), compact implementation.

Fabric is described by mid-level features of an ImageNet ResNet-18. A coreset of features from
defect-free fabric forms a memory bank; a patch is anomalous when it lies far from every
remembered patch. There is no gradient training, which is what allows a bank to be rebuilt for a
new fabric order in seconds.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from knitcheck.data.augment import jitter_lighting
from knitcheck.data.preprocess import correct_illumination

BACKBONE_URL = ("https://github.com/huggingface/pytorch-image-models/releases/download/"
                "v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth")
BACKBONE_SHA256 = "d63eafa07a6e32a39d328e364f8c9f89d671444ecc7f02aa0f7eb8882af3dd29"
_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def _imagenet_weights() -> dict:
    """Published in the old pickle format, so the file is verified before it is unpickled."""
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(BACKBONE_URL).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(BACKBONE_URL, str(path))
    if hashlib.sha256(path.read_bytes()).hexdigest() != BACKBONE_SHA256:
        raise RuntimeError(f"{path} does not match the expected checksum; delete it and retry")
    return torch.load(path, map_location="cpu", weights_only=False)


class Backbone(torch.nn.Module):
    """ResNet-18 up to layer3; returns layer2 and layer3 features on the layer2 grid."""

    def __init__(self, state: dict | None = None):
        super().__init__()
        from torchvision.models import resnet18

        net = resnet18(weights=None)
        if state is None:
            net.load_state_dict(_imagenet_weights())
        self.stem = torch.nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        if state is not None:
            self.load_state_dict(state)
        self.eval().requires_grad_(False)

    def forward(self, x):
        a = self.layer2(self.stem(x))
        b = self.layer3(a)
        a, b = (F.avg_pool2d(t, 3, 1, 1) for t in (a, b))
        b = F.interpolate(b, a.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([F.normalize(a, dim=1), F.normalize(b, dim=1)], 1)


def coreset(x: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    """Greedy farthest-point subset, on a random projection for speed."""
    if len(x) <= n:
        return x
    g = torch.Generator().manual_seed(int(rng.integers(2**31)))
    p = x @ (torch.randn(x.shape[1], 64, generator=g).to(x) / 8)
    picked = [int(rng.integers(len(x)))]
    dist = ((p - p[picked[0]]) ** 2).sum(1)
    for _ in range(n - 1):
        i = int(dist.argmax())
        picked.append(i)
        dist = torch.minimum(dist, ((p - p[i]) ** 2).sum(1))
    return x[picked]


class PatchCore:
    def __init__(self, imgsz: int = 320, illumination: str = "none", backbone: Backbone | None = None,
                 device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.imgsz, self.illumination = imgsz, illumination
        self.net = (backbone or Backbone()).to(self.device)
        self.bank: torch.Tensor | None = None
        self.threshold = float("inf")

    # --- features and maps ---
    def _size(self, h: int, w: int) -> tuple[int, int]:
        """Keeps the aspect ratio; sides are multiples of 16."""
        s = self.imgsz / max(h, w)
        return max(32, round(h * s / 16) * 16), max(32, round(w * s / 16) * 16)

    @torch.inference_mode()
    def features(self, img: np.ndarray) -> torch.Tensor:
        """BGR image -> (H, W, C) patch features."""
        img = correct_illumination(img, self.illumination)
        h, w = self._size(*img.shape[:2])
        rgb = cv2.cvtColor(cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        x = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255
        return self.net(((x - _MEAN) / _STD).to(self.device))[0].permute(1, 2, 0)

    def _map(self, feats: torch.Tensor, bank: torch.Tensor) -> np.ndarray:
        h, w, c = feats.shape
        d = torch.cdist(feats.reshape(-1, c), bank).amin(1).reshape(h, w).cpu().numpy()
        return cv2.GaussianBlur(d, (0, 0), 0.8)

    @torch.inference_mode()
    def anomaly_map(self, img: np.ndarray) -> np.ndarray:
        """Distance to the nearest remembered patch, on the feature grid."""
        if self.bank is None:
            raise RuntimeError("fit() has not been called")
        return self._map(self.features(img), self.bank)

    def score(self, img: np.ndarray) -> float:
        return float(self.anomaly_map(img).max())

    # --- fitting: defect-free images only ---
    @torch.inference_mode()
    def fit(self, images, bank_size=4000, candidates=60000, lighting_augment=True, seed=0):
        rng = np.random.default_rng(seed)
        images = list(images)
        share = max(16, candidates // max(1, len(images) * (2 if lighting_augment else 1)))
        parts = []
        for img in images:
            for v in [img, jitter_lighting(rng, img)] if lighting_augment else [img]:
                f = self.features(v)
                f = f.reshape(-1, f.shape[-1])
                parts.append(f[torch.as_tensor(rng.permutation(len(f))[:share])])
        self.bank = coreset(torch.cat(parts), bank_size, rng)
        return self

    def calibrate(self, normal_images, quantile=0.98) -> list[float]:
        """Sets the alarm threshold from held-out defect-free images. No defects are involved."""
        scores = [self.score(i) for i in normal_images]
        self.threshold = float(np.quantile(scores, quantile))
        return scores

    @torch.inference_mode()
    def refit_for_fabric(self, images, bank_size=2000, margin=1.05, seed=0) -> "PatchCore":
        """New model for one fabric order, from a few defect-free frames of it.

        The threshold comes from two-fold cross-scoring of those same frames, since a new order
        has no separate validation set."""
        images = list(images)
        if len(images) < 2:
            raise ValueError("need at least 2 defect-free frames")
        scores = []
        for k in (0, 1):
            half = PatchCore(self.imgsz, self.illumination, self.net, self.device)
            half.fit(images[k::2], bank_size, seed=seed)
            scores += [half.score(i) for i in images[1 - k::2]]
        new = PatchCore(self.imgsz, self.illumination, self.net, self.device)
        new.fit(images, bank_size, seed=seed)
        new.threshold = max(scores) * margin
        return new

    # --- localisation ---
    def boxes(self, amap: np.ndarray, height: int, width: int) -> list[tuple[float, tuple]]:
        """Connected regions above the threshold -> (peak score, box in image pixels)."""
        up = 4
        big = cv2.resize(amap, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
        base = float(np.median(amap))
        # one region per local peak above the threshold, cut at half the peak's height: features
        # spread well beyond a thin defect, so everything above the threshold would be far too wide
        peaks = (big == cv2.dilate(big, np.ones((5 * up, 5 * up), np.uint8))) & (big > self.threshold)
        taken = np.zeros(big.shape, bool)
        sx, sy = width / big.shape[1], height / big.shape[0]
        out = []
        for y, x in sorted(zip(*np.where(peaks)), key=lambda p: -big[p]):
            if taken[y, x]:
                continue
            peak = float(big[y, x])
            _, lab = cv2.connectedComponents((big > base + 0.5 * (peak - base)).astype(np.uint8), connectivity=8)
            region = lab == lab[y, x]
            if (region & taken).any():  # a shoulder of a stronger peak
                continue
            taken |= region
            ys, xs = np.where(region)
            out.append((peak, (xs.min() * sx, ys.min() * sy, (xs.max() + 1) * sx, (ys.max() + 1) * sy)))
        return [(p, tuple(float(v) for v in b)) for p, b in out]

    # --- storage ---
    def save(self, path: str | Path) -> None:
        torch.save({"imgsz": self.imgsz, "illumination": self.illumination, "threshold": self.threshold,
                    "bank": self.bank.half().cpu(),
                    "backbone": {k: v.half() if v.is_floating_point() else v
                                 for k, v in self.net.cpu().state_dict().items()}}, path)
        self.net.to(self.device)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "PatchCore":
        d = torch.load(path, map_location="cpu", weights_only=True)
        state = {k: v.float() if v.is_floating_point() else v for k, v in d["backbone"].items()}
        m = cls(d["imgsz"], d["illumination"], Backbone(state), device)
        m.bank, m.threshold = d["bank"].float().to(m.device), d["threshold"]
        return m
