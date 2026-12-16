# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Single-device Qwen3.5 text layouts. Both use 16 GDN key heads and two KV heads."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Layout:
    hidden: int
    q_heads: int
    v_heads: int
    layers: tuple[int, int, int]

    @property
    def value_dim(self):
        return self.v_heads * 128

    @property
    def conv_dim(self):
        return 4096 + self.value_dim

    @property
    def gated_qkv(self):
        return (2 * self.q_heads + 4) * 256


DENSE_08 = Layout(1024, 8, 16, (24, 18, 6))
MOE_35B = Layout(2048, 16, 32, (40, 30, 10))
