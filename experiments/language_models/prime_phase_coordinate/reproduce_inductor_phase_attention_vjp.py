"""Standalone eager-versus-Inductor phase-attention VJP reproducer.

Author: Carter Schonwald
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

import torch
import torch.nn.functional as F
from torch import Tensor

BATCH = 10
SEQUENCE_LENGTH = 257
HEADS = 13
PHASES_PER_HEAD = 37
ATTENTION_PHASES = HEADS * PHASES_PER_HEAD
RESIDUAL_PHASES = 263
ANGLE_STRIDE = (123648, ATTENTION_PHASES, PHASES_PER_HEAD, 1)
SCORE_STRIDE = (859040, 66080, SEQUENCE_LENGTH, 1)


def random_strided(shape: tuple[int, ...], stride: tuple[int, ...]) -> Tensor:
    tensor = torch.empty_strided(
        shape,
        stride,
        device="cuda",
        dtype=torch.float32,
    )
    return tensor.normal_()


def copy_for_gradient(tensor: Tensor) -> Tensor:
    copied = torch.empty_strided(
        tensor.shape,
        tensor.stride(),
        device=tensor.device,
        dtype=tensor.dtype,
    )
    copied.copy_(tensor)
    return copied.requires_grad_(True)


def flat_heads(values: Tensor) -> Tensor:
    return values.transpose(1, 2).reshape(
        BATCH,
        SEQUENCE_LENGTH,
        ATTENTION_PHASES,
    )


def quadrature_source(
    query: Tensor,
    value: Tensor,
    payload: Tensor,
    weights: Tensor,
) -> Tensor:
    query_cosine = torch.cos(query).transpose(1, 2)
    query_sine = torch.sin(query).transpose(1, 2)
    value_cosine = torch.cos(value).transpose(1, 2)
    value_sine = torch.sin(value).transpose(1, 2)
    attended_real = torch.matmul(weights, payload * value_cosine)
    attended_imaginary = torch.matmul(weights, payload * value_sine)
    parallel = query_cosine * attended_real + query_sine * attended_imaginary
    transverse = query_cosine * attended_imaginary - query_sine * attended_real
    return torch.cat((flat_heads(parallel), flat_heads(transverse)), dim=-1)


def full_attention_source(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    payload: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    query_cosine = torch.cos(query).transpose(1, 2)
    query_sine = torch.sin(query).transpose(1, 2)
    key_cosine = torch.cos(key).transpose(1, 2)
    key_sine = torch.sin(key).transpose(1, 2)
    first_harmonic = (
        torch.matmul(query_cosine, key_cosine.transpose(-2, -1))
        + torch.matmul(query_sine, key_sine.transpose(-2, -1))
    ) / math.sqrt(PHASES_PER_HEAD)

    query_double = 2.0 * query
    key_double = 2.0 * key
    query_double_cosine = torch.cos(query_double).transpose(1, 2)
    query_double_sine = torch.sin(query_double).transpose(1, 2)
    key_double_cosine = torch.cos(key_double).transpose(1, 2)
    key_double_sine = torch.sin(key_double).transpose(1, 2)
    double_cosine = (
        torch.matmul(query_double_cosine, key_double_cosine.transpose(-2, -1))
        + torch.matmul(query_double_sine, key_double_sine.transpose(-2, -1))
    ) / math.sqrt(PHASES_PER_HEAD)
    double_sine = (
        torch.matmul(query_double_sine, key_double_cosine.transpose(-2, -1))
        - torch.matmul(query_double_cosine, key_double_sine.transpose(-2, -1))
    ) / math.sqrt(PHASES_PER_HEAD)
    amplitude = harmonic_amplitude[None, :, None, None]
    offset = harmonic_offset[None, :, None, None]
    shifted_double = double_cosine * torch.cos(offset)
    shifted_double = shifted_double + double_sine * torch.sin(offset)
    scores = (first_harmonic + amplitude * shifted_double) / torch.sqrt(
        1.0 + amplitude.square()
    )
    causal_mask = torch.ones_like(scores, dtype=torch.bool).tril()
    weights = torch.softmax(
        scores.masked_fill(~causal_mask, float("-inf")).float(),
        dim=-1,
    )
    return quadrature_source(query, value, payload, weights)


def projected_attention_increment(
    residual: Tensor,
    carrier: Tensor,
    sequence_turn: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    payload_weight: Tensor,
    output_weight: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    residual_features = torch.cat((torch.sin(residual), torch.cos(residual)), dim=-1)
    content = F.linear(residual_features, content_weight, content_bias)
    content_query, content_key, content_value = content.chunk(3, dim=-1)
    query = content_query.view(BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    key = content_key.view(BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    value = content_value.view(BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    query = query + carrier + sequence_turn
    key = key + carrier + sequence_turn
    value = value + carrier
    payload = F.linear(residual_features, payload_weight).view(
        BATCH,
        SEQUENCE_LENGTH,
        HEADS,
        PHASES_PER_HEAD,
    )
    payload = payload.transpose(1, 2)
    source = full_attention_source(
        query,
        key,
        value,
        payload,
        harmonic_amplitude,
        harmonic_offset,
    )
    return F.linear(source, output_weight)


def projected_attention_residual(*inputs: Tensor) -> Tensor:
    residual = inputs[0]
    increment = projected_attention_increment(*inputs)
    return torch.remainder(residual + increment + math.pi, math.tau) - math.pi


def residual_features(residual: Tensor) -> Tensor:
    return torch.cat((torch.sin(residual), torch.cos(residual)), dim=-1)


def projected_turn(residual: Tensor, weight: Tensor, bias: Tensor) -> Tensor:
    return F.linear(residual_features(residual), weight, bias).view(
        BATCH,
        SEQUENCE_LENGTH,
        HEADS,
        PHASES_PER_HEAD,
    )


def combined_projected_source(
    residual: Tensor,
    fixed_payload: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    content = F.linear(residual_features(residual), content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_shape = (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    return full_attention_source(
        query.view(head_shape),
        key.view(head_shape),
        value.view(head_shape),
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def combined_projected_output(
    residual: Tensor,
    fixed_payload: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    output_weight: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    source = combined_projected_source(
        residual,
        fixed_payload,
        content_weight,
        content_bias,
        harmonic_amplitude,
        harmonic_offset,
    )
    return F.linear(source, output_weight)


def combined_projected_payload_source(
    residual: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    payload_weight: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    features = residual_features(residual)
    content = F.linear(features, content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_shape = (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    payload = F.linear(features, payload_weight).view(head_shape).transpose(1, 2)
    return full_attention_source(
        query.view(head_shape),
        key.view(head_shape),
        value.view(head_shape),
        payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def combined_projected_offset_source(
    residual: Tensor,
    fixed_payload: Tensor,
    carrier: Tensor,
    sequence_turn: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    content = F.linear(residual_features(residual), content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_shape = (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    query = query.view(head_shape) + carrier + sequence_turn
    key = key.view(head_shape) + carrier + sequence_turn
    value = value.view(head_shape) + carrier
    return full_attention_source(
        query,
        key,
        value,
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def combined_projected_carrier_source(
    residual: Tensor,
    fixed_payload: Tensor,
    carrier: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    zero_sequence = torch.zeros(
        (BATCH, SEQUENCE_LENGTH, 1, 1),
        device=residual.device,
        dtype=residual.dtype,
    )
    return combined_projected_offset_source(
        residual,
        fixed_payload,
        carrier,
        zero_sequence,
        content_weight,
        content_bias,
        harmonic_amplitude,
        harmonic_offset,
    )


def combined_projected_sequence_source(
    residual: Tensor,
    fixed_payload: Tensor,
    sequence_turn: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    content = F.linear(residual_features(residual), content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_shape = (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    return full_attention_source(
        query.view(head_shape) + sequence_turn,
        key.view(head_shape) + sequence_turn,
        value.view(head_shape),
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def combined_projected_distinct_offsets_source(
    residual: Tensor,
    fixed_payload: Tensor,
    query_offset: Tensor,
    key_offset: Tensor,
    value_offset: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    content = F.linear(residual_features(residual), content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_shape = (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD)
    return full_attention_source(
        query.view(head_shape) + query_offset,
        key.view(head_shape) + key_offset,
        value.view(head_shape) + value_offset,
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def projected_query_source(
    residual: Tensor,
    fixed_key: Tensor,
    fixed_value: Tensor,
    fixed_payload: Tensor,
    turn_weight: Tensor,
    turn_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    return full_attention_source(
        projected_turn(residual, turn_weight, turn_bias),
        fixed_key,
        fixed_value,
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def projected_key_source(
    residual: Tensor,
    fixed_query: Tensor,
    fixed_value: Tensor,
    fixed_payload: Tensor,
    turn_weight: Tensor,
    turn_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    return full_attention_source(
        fixed_query,
        projected_turn(residual, turn_weight, turn_bias),
        fixed_value,
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def projected_value_source(
    residual: Tensor,
    fixed_query: Tensor,
    fixed_key: Tensor,
    fixed_payload: Tensor,
    turn_weight: Tensor,
    turn_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    return full_attention_source(
        fixed_query,
        fixed_key,
        projected_turn(residual, turn_weight, turn_bias),
        fixed_payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def gradient_metrics(eager: Tensor, compiled: Tensor) -> dict[str, float]:
    eager64 = eager.detach().double().flatten()
    compiled64 = compiled.detach().double().flatten()
    difference = eager64 - compiled64
    return {
        "cosine": F.cosine_similarity(eager64, compiled64, dim=0).item(),
        "maximum_absolute": difference.abs().max().item(),
        "relative_l2": (difference.norm() / eager64.norm().clamp_min(1.0e-30)).item(),
    }


def compare(
    name: str,
    function: Callable[..., Tensor],
    inputs: tuple[Tensor, ...],
    *,
    maximum_fusion_size: int | None = None,
) -> dict[str, object]:
    eager_inputs = tuple(copy_for_gradient(tensor) for tensor in inputs)
    compiled_inputs = tuple(copy_for_gradient(tensor) for tensor in inputs)
    if maximum_fusion_size is None:
        compiled_function = torch.compile(
            function,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
        )
    else:
        compiled_function = torch.compile(
            function,
            backend="inductor",
            fullgraph=True,
            dynamic=False,
            options={"max_fusion_size": maximum_fusion_size},
        )
    eager_output = function(*eager_inputs)
    compiled_output = compiled_function(*compiled_inputs)
    torch.manual_seed(0xBAD5EED)
    cotangent = torch.randn_like(eager_output)
    eager_output.backward(cotangent)
    compiled_output.backward(cotangent)
    gradients: dict[str, dict[str, float]] = {}
    for index, (eager_input, compiled_input) in enumerate(
        zip(eager_inputs, compiled_inputs, strict=True)
    ):
        if eager_input.grad is None or compiled_input.grad is None:
            raise RuntimeError(f"input {index} did not produce a gradient")
        gradients[f"input_{index}"] = gradient_metrics(
            eager_input.grad,
            compiled_input.grad,
        )
    return {
        "forward_maximum_absolute": (eager_output - compiled_output).abs().max().item(),
        "gradients": gradients,
        "name": name,
    }


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("this reproducer requires CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    query = random_strided(
        (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD),
        ANGLE_STRIDE,
    )
    key = random_strided(
        (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD),
        ANGLE_STRIDE,
    )
    value = random_strided(
        (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD),
        ANGLE_STRIDE,
    )
    payload = torch.randn(
        (BATCH, HEADS, SEQUENCE_LENGTH, PHASES_PER_HEAD),
        device="cuda",
    )
    score_seed = random_strided(
        (BATCH, HEADS, SEQUENCE_LENGTH, SEQUENCE_LENGTH),
        SCORE_STRIDE,
    )
    causal_mask = torch.ones_like(score_seed, dtype=torch.bool).tril()
    fixed_weights = torch.softmax(
        score_seed.masked_fill(~causal_mask, float("-inf")),
        dim=-1,
    ).detach()
    harmonic_amplitude = torch.randn(HEADS, device="cuda")
    harmonic_offset = torch.randn(HEADS, device="cuda")
    residual = torch.randn(
        (BATCH, SEQUENCE_LENGTH, RESIDUAL_PHASES),
        device="cuda",
    )
    carrier = random_strided(
        (BATCH, SEQUENCE_LENGTH, HEADS, PHASES_PER_HEAD),
        ANGLE_STRIDE,
    )
    sequence_turn = torch.randn(
        (BATCH, SEQUENCE_LENGTH, 1, 1),
        device="cuda",
    )
    content_weight = torch.empty(
        (3 * ATTENTION_PHASES, 2 * RESIDUAL_PHASES),
        device="cuda",
    )
    content_bias = torch.empty(3 * ATTENTION_PHASES, device="cuda")
    payload_weight = torch.empty(
        (ATTENTION_PHASES, 2 * RESIDUAL_PHASES),
        device="cuda",
    )
    output_weight = torch.empty(
        (RESIDUAL_PHASES, 2 * ATTENTION_PHASES),
        device="cuda",
    )
    torch.nn.init.kaiming_uniform_(content_weight, a=math.sqrt(5.0))
    torch.nn.init.uniform_(
        content_bias,
        -1.0 / math.sqrt(2 * RESIDUAL_PHASES),
        1.0 / math.sqrt(2 * RESIDUAL_PHASES),
    )
    torch.nn.init.kaiming_uniform_(payload_weight, a=math.sqrt(5.0))
    torch.nn.init.kaiming_uniform_(output_weight, a=math.sqrt(5.0))
    turn_weight = content_weight[:ATTENTION_PHASES].clone()
    turn_bias = content_bias[:ATTENTION_PHASES].clone()
    projected_inputs = (
        residual,
        carrier,
        sequence_turn,
        content_weight,
        content_bias,
        payload_weight,
        output_weight,
        harmonic_amplitude,
        harmonic_offset,
    )
    results = (
        compare(
            "fixed_weight_quadrature",
            quadrature_source,
            (query, value, payload, fixed_weights),
        ),
        compare(
            "full_harmonic_attention",
            full_attention_source,
            (
                query,
                key,
                value,
                payload,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "projected_attention_increment",
            projected_attention_increment,
            projected_inputs,
        ),
        compare(
            "projected_attention_residual",
            projected_attention_residual,
            projected_inputs,
        ),
        compare(
            "combined_projected_source",
            combined_projected_source,
            (
                residual,
                payload,
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_output",
            combined_projected_output,
            (
                residual,
                payload,
                content_weight,
                content_bias,
                output_weight,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_payload_source",
            combined_projected_payload_source,
            (
                residual,
                content_weight,
                content_bias,
                payload_weight,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_offset_source",
            combined_projected_offset_source,
            (
                residual,
                payload,
                carrier,
                sequence_turn,
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_carrier_source",
            combined_projected_carrier_source,
            (
                residual,
                payload,
                carrier,
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_carrier_source_fusion_cap_1",
            combined_projected_carrier_source,
            (
                residual,
                payload,
                carrier,
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
            maximum_fusion_size=1,
        ),
        compare(
            "combined_projected_sequence_source",
            combined_projected_sequence_source,
            (
                residual,
                payload,
                sequence_turn,
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "combined_projected_distinct_offsets_source",
            combined_projected_distinct_offsets_source,
            (
                residual,
                payload,
                carrier.clone(),
                carrier.clone(),
                carrier.clone(),
                content_weight,
                content_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "projected_query_source",
            projected_query_source,
            (
                residual,
                key,
                value,
                payload,
                turn_weight,
                turn_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "projected_key_source",
            projected_key_source,
            (
                residual,
                query,
                value,
                payload,
                turn_weight,
                turn_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
        compare(
            "projected_value_source",
            projected_value_source,
            (
                residual,
                query,
                key,
                payload,
                turn_weight,
                turn_bias,
                harmonic_amplitude,
                harmonic_offset,
            ),
        ),
    )
    torch.cuda.synchronize()
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
