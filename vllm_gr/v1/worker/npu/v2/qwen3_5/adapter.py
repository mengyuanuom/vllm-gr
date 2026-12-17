# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model state under the v0.34 Ascend V2 Beam protocol."""

from contextlib import contextmanager

from vllm_gr.platforms.ascend.beam.base import BeamStageInputs

from .layout import DENSE_08


class Qwen35Adapter:
    """Bind per-worker history to the common Beam execution path."""

    @property
    def partition(self):
        return None

    @property
    def returns_output(self):
        return True

    def _create_state(self, config):
        from .state import HybridState

        return HybridState(config, self.layout)

    def __init__(self, layout=DENSE_08):
        self.layout = layout
        self.state = None

    def reset(self) -> None:
        self.state = None

    def set_parents(self, tokens, parents) -> None:
        if self.state is None:
            raise RuntimeError("Beam parents require a completed Prefill")
        self.state.set_parents(tokens, parents)

    @contextmanager
    def prepare_stage(self, config, stage: BeamStageInputs):
        view = stage.view
        if view.batch_size != 1 or not stage.constrained:
            raise ValueError("Qwen3.5 requires one constrained request")
        if view.stage_index not in (0, 1, 2) or stage.is_last != (view.stage_index == 2):
            raise ValueError("Expected one Prefill followed by two Decode steps")
        if (
            view.output_width != view.beam_width
            or view.candidate_top_k != view.beam_width
            or any(w != view.beam_width for w in view.dynamic_beam_widths or ())
        ):
            raise ValueError("Qwen3.5 requires a fixed Beam width and matching candidate width")
        if self.state is None:
            if view.kind != "prefill":
                raise RuntimeError("Decode requires a completed Prefill")
            self.state = self._create_state(config)
        with self.state.forward(view, stage.is_last):
            yield self.state.plan(stage)
