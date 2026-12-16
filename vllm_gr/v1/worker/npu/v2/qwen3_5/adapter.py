# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Qwen3.5 hybrid model graphs under the v0.34 Ascend V2 Beam protocol."""

import torch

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
        from .graph import DenseGraph

        return DenseGraph(config, self.layout)

    def __init__(self, layout=DENSE_08):
        self.layout = layout
        self.graph = None

    def reset(self) -> None:
        self.graph = None

    def set_parents(self, tokens, parents) -> None:
        if self.graph is None:
            raise RuntimeError("Beam parents require a completed Prefill")
        self.graph.set_parents(tokens, parents)

    def forward_stage(self, execution, frame, metadata, view):
        from vllm.config import CUDAGraphMode
        from vllm_ascend.ascend_forward_context import set_ascend_forward_context

        runtime = execution.runner
        model = runtime.get_model()
        if view.batch_size != 1 or view.output_width != 128 or view.candidate_top_k != 128:
            raise ValueError("Qwen3.5 requires batch 1 and fixed Beam128")
        if view.stage_index not in (0, 1, 2) or metadata.is_last_stage != (view.stage_index == 2):
            raise ValueError("Expected one Prefill followed by two Decode steps")
        if execution._active_backend is None or tuple(view.num_prompt_tokens_by_request) != (
            10240,
        ):
            raise ValueError("Expected a constrained 10240-token request")
        if view.kind == "prefill":
            (req,) = frame.scheduled_new_reqs
            if (
                req.req_id != view.request_ids[0]
                or req.num_computed_tokens
                or req.replay_start
                or len(req.prefill_token_ids) != 10240
                or frame.num_scheduled_tokens[req.req_id] != 10240
            ):
                raise ValueError("Qwen requires one complete cold Prefill")
            ids = torch.tensor(req.prefill_token_ids, dtype=torch.int32, device=runtime.device)
            pos = torch.arange(10240, device=runtime.device)
        else:
            if execution.beams is None or view.input_width != 128:
                raise RuntimeError("Missing previous Beam128 state")
            ids = execution.beams.latest_token_ids.reshape(-1).to(torch.int32).contiguous()
            pos = execution._decode_positions[view.stage_index - 1]
        if self.graph is None:
            if view.kind != "prefill":
                raise RuntimeError("Decode requires a completed Prefill")
            self.graph = self._create_graph(runtime.vllm_config)
        graph = self.graph
        with (
            graph.forward(view, metadata.is_last_stage),
            set_ascend_forward_context(
                {},
                runtime.vllm_config,
                num_tokens=ids.numel(),
                model_instance=model,
                aclgraph_runtime_mode=CUDAGraphMode.NONE,
                skip_compiled=True,
            ),
        ):
            hidden = graph.run(
                model, input_ids=ids, positions=pos, intermediate_tensors=None, inputs_embeds=None
            )
            logits = model.compute_logits(hidden[-1:] if view.kind == "prefill" else hidden)
        rows = 1 if view.kind == "prefill" else graph.rows
        if logits is None or logits.shape[0] != rows:
            raise RuntimeError("Qwen rank-local logit shape mismatch")
        return logits
