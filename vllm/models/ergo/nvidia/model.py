# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ergo MoE text model.

The residual stream stays in fp32 and is rounded to the model dtype only at
projection inputs. Module names follow the checkpoint.
"""

from collections.abc import Iterable
from itertools import islice

import torch
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from vllm.model_executor.models.interfaces import (
    EagleModelMixin,
    MixtureOfExperts,
    SupportsEagle3,
    SupportsPP,
)
from vllm.model_executor.models.utils import (
    AutoWeightsLoader,
    PPMissingLayer,
    WeightsMapper,
    extract_layer_index,
    make_layers,
    spec_decode_needs_target_embed,
)
from vllm.sequence import IntermediateTensors

from ..configs import ErgoConfig
from .attention import ErgoAttention
from .moe import ErgoMLP, ErgoMoE, non_expert_linear_quant_config
from .norm import ErgoResidual, ErgoRMSNorm
from .ops.norm import residual_norm


class ErgoDecoderLayer(nn.Module):
    def __init__(
        self,
        vllm_config: VllmConfig,
        layer_id: int,
        prefix: str,
    ) -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        hidden_size = config.hidden_size
        eps = config.rms_norm_eps
        quant_config = vllm_config.quant_config
        linear_quant_config = non_expert_linear_quant_config(quant_config)
        self.attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.attention = ErgoAttention(
            config,
            layer_id,
            vllm_config.cache_config,
            linear_quant_config,
            prefix=f"{prefix}.attention",
        )
        self.post_attention_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_attention_residual = ErgoResidual(hidden_size)
        self.ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.feed_forward: nn.Module
        if not config.num_experts:
            raise NotImplementedError("Dense Ergo models are not supported yet")
        if config.is_moe_layer(layer_id):
            self.feed_forward = ErgoMoE(
                vllm_config,
                config,
                prefix=f"{prefix}.feed_forward",
            )
        else:
            self.feed_forward = ErgoMLP(
                config,
                linear_quant_config,
                prefix=f"{prefix}.feed_forward",
            )
        self.post_ffn_norm = ErgoRMSNorm(hidden_size, eps)
        self.post_ffn_residual = ErgoResidual(hidden_size)

    def forward(
        self,
        positions: torch.Tensor,
        residual: torch.Tensor,
        attention_input: torch.Tensor,
        next_norm: ErgoRMSNorm,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Takes the normed attention input, returns the new residual and the
        input of `next_norm`'s projection (the next block or the head)."""
        residual, ffn_input = residual_norm(
            self.attention(positions, attention_input),
            residual,
            self.post_attention_norm.weight,
            self.post_attention_residual.branch_coefficient,
            self.post_attention_residual.residual_coefficient,
            self.ffn_norm.weight,
            self.post_attention_norm.eps,
        )
        shared = shared_scale = None
        if isinstance(self.feed_forward, ErgoMoE):
            ffn_output, shared = self.feed_forward(ffn_input)
            shared_scale = self.feed_forward.shared_expert_output_norm.scale
        else:
            ffn_output = self.feed_forward(ffn_input)
        return residual_norm(
            ffn_output,
            residual,
            self.post_ffn_norm.weight,
            self.post_ffn_residual.branch_coefficient,
            self.post_ffn_residual.residual_coefficient,
            next_norm.weight,
            self.post_ffn_norm.eps,
            shared=shared,
            shared_scale=shared_scale,
        )


class ErgoNextStageNorm(nn.Module):
    """The `attention_norm` of the first layer of the next pipeline stage.

    A layer applies the next layer's `attention_norm` in its last fused update,
    so a stage that is not the last one holds this in place of that layer.
    """

    def __init__(self, config: ErgoConfig) -> None:
        super().__init__()
        self.attention_norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)


@support_torch_compile(
    dynamic_arg_dims={"input_ids": 0, "positions": -1, "intermediate_tensors": 0}
)
class ErgoModel(nn.Module, EagleModelMixin):
    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.dtype = vllm_config.model_config.dtype
        if get_pp_group().is_first_rank or spec_decode_needs_target_embed(vllm_config):
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                params_dtype=torch.float32,
                prefix=f"{prefix}.embed_tokens",
            )
        else:
            self.embed_tokens = PPMissingLayer()
        self.start_layer, self.end_layer, self.layers = make_layers(
            config.num_hidden_layers,
            lambda prefix: ErgoDecoderLayer(
                vllm_config, extract_layer_index(prefix), prefix=prefix
            ),
            prefix=f"{prefix}.layers",
        )
        if get_pp_group().is_last_rank:
            self.norm = ErgoRMSNorm(config.hidden_size, config.rms_norm_eps)
        else:
            self.norm = PPMissingLayer()
            self.layers[self.end_layer] = ErgoNextStageNorm(config)

    def make_empty_intermediate_tensors(
        self, batch_size: int, dtype: torch.dtype, device: torch.device
    ) -> IntermediateTensors:
        hidden_size = self.config.hidden_size
        return IntermediateTensors(
            {
                "hidden_states": torch.zeros(
                    (batch_size, hidden_size), dtype=dtype, device=device
                ),
                # The residual stream stays in fp32 across stages.
                "residual": torch.zeros(
                    (batch_size, hidden_size), dtype=torch.float32, device=device
                ),
            }
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if get_pp_group().is_first_rank:
            if inputs_embeds is None:
                assert input_ids is not None
                inputs_embeds = self.embed_input_ids(input_ids)
            residual = inputs_embeds.float()
            hidden_states = self.layers[0].attention_norm(residual).to(self.dtype)
        else:
            assert intermediate_tensors is not None
            residual = intermediate_tensors["residual"]
            hidden_states = intermediate_tensors["hidden_states"]
        aux_hidden_states: list[torch.Tensor] = []
        for layer_id, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            # The aux state of layer i is the output of layer i - 1.
            if layer_id in self.aux_hidden_state_layers:
                aux_hidden_states.append(residual.to(self.dtype))
            next_norm = (
                self.layers[layer_id + 1].attention_norm
                if layer_id + 1 < len(self.layers)
                else self.norm
            )
            residual, hidden_states = layer(
                positions, residual, hidden_states, next_norm
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        if aux_hidden_states:
            return hidden_states, aux_hidden_states
        return hidden_states


class ErgoForCausalLM(nn.Module, SupportsEagle3, SupportsPP, MixtureOfExperts):
    hf_to_vllm_mapper = WeightsMapper(
        orig_to_new_prefix={
            "tok_embeddings.": "model.embed_tokens.",
            "layers.": "model.layers.",
            "norm.": "model.norm.",
            "output.": "lm_head.",
        },
        orig_to_new_suffix={
            ".gate_kernel": ".gate.weight",
            ".shared_up_proj": ".shared_up_proj.weight",
            ".shared_down_proj": ".shared_down_proj.weight",
            ".expert_output_norm.scale": (
                ".experts.routed_experts.expert_output_norm_scale"
            ),
        },
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        config: ErgoConfig = vllm_config.model_config.hf_config
        self.config = config
        self.model = ErgoModel(vllm_config=vllm_config, prefix=f"{prefix}model")
        if get_pp_group().is_last_rank:
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=f"{prefix}lm_head",
            )
        else:
            self.lm_head = PPMissingLayer()
        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

        moe_ffns = [m for m in self.modules() if isinstance(m, ErgoMoE)]
        self.moe_layers = [m.experts for m in moe_ffns]
        example = moe_ffns[0]
        self.num_moe_layers = len(moe_ffns)
        self.num_expert_groups = 1
        self.num_logical_experts = example.n_logical_experts
        self.num_physical_experts = example.n_physical_experts
        self.num_local_physical_experts = example.n_local_physical_experts
        self.num_routed_experts = example.n_logical_experts
        # The shared expert is never a routed (EPLB) expert slot.
        self.num_shared_experts = 0
        self.num_redundant_experts = example.n_redundant_experts

    def update_physical_experts_metadata(
        self,
        num_physical_experts: int,
        num_local_physical_experts: int,
    ) -> None:
        raise NotImplementedError("Ergo does not support elastic EP.")

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        return self.logits_processor(self.lm_head, hidden_states)

    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """This TP rank's vocab shard of `compute_logits`, not gathered."""
        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)

    @staticmethod
    def _transpose_in_out(
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, torch.Tensor]]:
        # The router and shared-expert weights are stored `[in, out]`.
        for name, weight in weights:
            if name.endswith((".gate_kernel", ".shared_up_proj", ".shared_down_proj")):
                weight = weight.t()
            yield name, weight

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            # `ErgoNextStageNorm` holds only the `attention_norm` of this layer.
            ignore_unexpected_prefixes=[f"model.layers.{self.model.end_layer}."],
        )
        return loader.load_weights(
            self._transpose_in_out(weights), mapper=self.hf_to_vllm_mapper
        )
