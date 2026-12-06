"""Pickle-stable module definitions for pruned YOLO checkpoints (p2b-pruning-20261024).

Pruned checkpoints are saved as whole Ultralytics DetectionModel objects (the pruned widths cannot be rebuilt from
YAML), so every custom class they contain must be importable under the same top-level module name wherever the
checkpoint is unpickled (trainer, exporter, scorer). This file is that module: keep it tiny and never rename it.

C2fV2 replaces Ultralytics C2f/C3k2 `cv1(x).chunk(2, 1)` by two 1x1 convolutions (cv0, cv1) holding the two halves
of the original cv1 weights and BatchNorm. It is numerically equivalent (gate in p2b_prune.convert_c2f_to_v2) and
lets Torch-Pruning DepGraph prune the two halves independently; `chunk` cannot be pruned unevenly.
"""
from __future__ import annotations

import torch
from torch import nn


class C2fV2(nn.Module):
    """C2f / C3k2 without chunk: y = [cv0(x), cv1(x)] + [m_i(y[-1])]; out = cv2(cat(y))."""

    def __init__(self, cv0, cv1, cv2, m, source_type):
        super().__init__()
        self.cv0, self.cv1, self.cv2, self.m = cv0, cv1, cv2, m
        self.source_type = source_type  # 'C3k2' or 'C2f' (provenance only)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = [self.cv0(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
