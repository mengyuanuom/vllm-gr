# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""TP attention heads with optional SP token rows on the configured communicator."""

from ..parallel.collectives import TensorParallelContext
from ..qwen3_5.layout import MOE_35B
from ..qwen3_5.state import HybridState


class TPState(HybridState):
    """Share GDN and GQA histories independently of the collective owner."""

    def __init__(self, config, tp: TensorParallelContext):
        super().__init__(config, MOE_35B)
        self.tp = tp
        self.layout = tp.layout
        self.rank = self.layout.rank
        self.size = self.layout.size
        self.partition = None
        self.shards: dict[str, dict] = {}

    def _configure_rows(self):
        self.start, self.rows, self.partition = self.tp.input_rows(
            self.total_rows, prefill=self.prefill
        )

    def _selected_hidden(self, hidden):
        selected = super()._selected_hidden(hidden)
        return self.tp.final_prompt_row(selected) if self.prefill else selected

    def _attention_kernels(self):
        from . import gdn, gqa

        return gdn.forward, gqa.forward

    def _attention_layers(self, model):
        if self.tp.policy.replicated_experts:
            yield from super()._attention_layers(model)
            return
        # Check the loaded decoder, not just the requested FlashComm flag.
        from vllm.model_executor.models.qwen3_5 import Qwen3_5DecoderLayer

        layers = [layer for layer in model.modules() if isinstance(layer, Qwen3_5DecoderLayer)]
        self._validate_layers(layers)
        yield from super()._attention_layers(model)

    def _validate_layers(self, layers):
        sp = self.tp.policy.flashcomm
        ep = self.tp.policy.ep_size
        if len(layers) != self.expected_layers[0]:
            raise RuntimeError("Missing Qwen3.5 decoder layers")
        for layer in layers:
            moe = layer.mlp.experts.moe_config
            if (
                layer.use_attn_reduce_scatter_for_moe != sp
                or moe.is_sequence_parallel != sp
                or moe.ep_size != ep
            ):
                raise RuntimeError("Qwen3.5 SP/EP layout differs from the requested mode")
