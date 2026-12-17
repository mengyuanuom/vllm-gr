# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model graphs under the v0.34 Ascend V2 Beam protocol."""

from vllm_gr.platforms.ascend.beam.base import BeamStageInputs

from .layout import DENSE_08


class Qwen35Adapter:
    """Own one graph bank per Beam execution, never across workers."""

    @property
    def partition(self):
        return None

    @property
    def returns_output(self):
        return True

    def _create_graph(self, config):
        from .graph import HybridGraph

        return HybridGraph(config, self.layout)

    def __init__(self, layout=DENSE_08):
        self.layout = layout
        self.graph = None

    def reset(self) -> None:
        self.graph = None

    def set_parents(self, tokens, parents) -> None:
        if self.graph is None:
            raise RuntimeError("Beam parents require a completed Prefill")
        self.graph.set_parents(tokens, parents)

    def forward_stage(self, model, config, stage: BeamStageInputs):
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
        if self.graph is None:
            if view.kind != "prefill":
                raise RuntimeError("Decode requires a completed Prefill")
            self.graph = self._create_graph(config)
        with self.graph.forward(view, stage.is_last):
            return self.graph.run(model, stage.input_ids, stage.positions)
