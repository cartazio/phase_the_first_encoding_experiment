"""Minimal eager-versus-Inductor VJP failure for a shared phase offset.

Author: Carter Schonwald
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Callable, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


def phase_attention_source(
    query: Tensor,
    key: Tensor,
    value: Tensor,
    payload: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    batch, length, heads, head_width = query.shape
    query_cosine = torch.cos(query).transpose(1, 2)
    query_sine = torch.sin(query).transpose(1, 2)
    key_cosine = torch.cos(key).transpose(1, 2)
    key_sine = torch.sin(key).transpose(1, 2)
    first_harmonic = (
        torch.matmul(query_cosine, key_cosine.transpose(-2, -1))
        + torch.matmul(query_sine, key_sine.transpose(-2, -1))
    ) / math.sqrt(head_width)

    query_double = 2.0 * query
    key_double = 2.0 * key
    query_double_cosine = torch.cos(query_double).transpose(1, 2)
    query_double_sine = torch.sin(query_double).transpose(1, 2)
    key_double_cosine = torch.cos(key_double).transpose(1, 2)
    key_double_sine = torch.sin(key_double).transpose(1, 2)
    double_cosine = (
        torch.matmul(query_double_cosine, key_double_cosine.transpose(-2, -1))
        + torch.matmul(query_double_sine, key_double_sine.transpose(-2, -1))
    ) / math.sqrt(head_width)
    double_sine = (
        torch.matmul(query_double_sine, key_double_cosine.transpose(-2, -1))
        - torch.matmul(query_double_cosine, key_double_sine.transpose(-2, -1))
    ) / math.sqrt(head_width)
    amplitude = harmonic_amplitude[None, :, None, None]
    offset = harmonic_offset[None, :, None, None]
    shifted_double = double_cosine * torch.cos(offset)
    shifted_double = shifted_double + double_sine * torch.sin(offset)
    scores = (first_harmonic + amplitude * shifted_double) / torch.sqrt(
        1.0 + amplitude.square()
    )
    causal_mask = torch.ones_like(scores, dtype=torch.bool).tril()
    weights = torch.softmax(scores.masked_fill(~causal_mask, float("-inf")), dim=-1)

    value_cosine = torch.cos(value).transpose(1, 2)
    value_sine = torch.sin(value).transpose(1, 2)
    attended_real = torch.matmul(weights, payload * value_cosine)
    attended_imaginary = torch.matmul(weights, payload * value_sine)
    parallel = query_cosine * attended_real + query_sine * attended_imaginary
    transverse = query_cosine * attended_imaginary - query_sine * attended_real
    flat_shape = (batch, length, heads * head_width)
    return torch.cat(
        (
            parallel.transpose(1, 2).reshape(flat_shape),
            transverse.transpose(1, 2).reshape(flat_shape),
        ),
        dim=-1,
    )


def projected_turns(
    residual: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    heads: int,
) -> tuple[Tensor, Tensor, Tensor]:
    batch, length, _ = residual.shape
    features = torch.cat((torch.sin(residual), torch.cos(residual)), dim=-1)
    content = F.linear(features, content_weight, content_bias)
    query, key, value = content.chunk(3, dim=-1)
    head_width = query.shape[-1] // heads
    head_shape = (batch, length, heads, head_width)
    return query.view(head_shape), key.view(head_shape), value.view(head_shape)


def shared_offset_source(
    residual: Tensor,
    payload: Tensor,
    shared_offset: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    heads = payload.shape[1]
    query, key, value = projected_turns(
        residual,
        content_weight,
        content_bias,
        heads,
    )
    return phase_attention_source(
        query + shared_offset,
        key + shared_offset,
        value + shared_offset,
        payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def distinct_offset_source(
    residual: Tensor,
    payload: Tensor,
    query_offset: Tensor,
    key_offset: Tensor,
    value_offset: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
    harmonic_amplitude: Tensor,
    harmonic_offset: Tensor,
) -> Tensor:
    heads = payload.shape[1]
    query, key, value = projected_turns(
        residual,
        content_weight,
        content_bias,
        heads,
    )
    return phase_attention_source(
        query + query_offset,
        key + key_offset,
        value + value_offset,
        payload,
        harmonic_amplitude,
        harmonic_offset,
    )


def standard_attention_source(query: Tensor, key: Tensor, value: Tensor) -> Tensor:
    batch, length, heads, head_width = query.shape
    query_heads = query.transpose(1, 2)
    key_heads = key.transpose(1, 2)
    value_heads = value.transpose(1, 2)
    scores = torch.matmul(query_heads, key_heads.transpose(-2, -1)) / math.sqrt(
        head_width
    )
    causal_mask = torch.ones_like(scores, dtype=torch.bool).tril()
    weights = torch.softmax(scores.masked_fill(~causal_mask, float("-inf")), dim=-1)
    attended = torch.matmul(weights, value_heads)
    return attended.transpose(1, 2).reshape(batch, length, heads * head_width)


def shared_offset_standard_source(
    residual: Tensor,
    shared_offset: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
) -> Tensor:
    heads = shared_offset.shape[2]
    query, key, value = projected_turns(
        residual,
        content_weight,
        content_bias,
        heads,
    )
    return standard_attention_source(
        query + shared_offset,
        key + shared_offset,
        value + shared_offset,
    )


def distinct_offset_standard_source(
    residual: Tensor,
    query_offset: Tensor,
    key_offset: Tensor,
    value_offset: Tensor,
    content_weight: Tensor,
    content_bias: Tensor,
) -> Tensor:
    heads = query_offset.shape[2]
    query, key, value = projected_turns(
        residual,
        content_weight,
        content_bias,
        heads,
    )
    return standard_attention_source(
        query + query_offset,
        key + key_offset,
        value + value_offset,
    )


def copy_for_gradient(tensor: Tensor) -> Tensor:
    return tensor.detach().clone().requires_grad_(True)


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
    function: Callable[..., Tensor],
    names: Sequence[str],
    inputs: Sequence[Tensor],
) -> dict[str, object]:
    eager_inputs = tuple(copy_for_gradient(tensor) for tensor in inputs)
    compiled_inputs = tuple(copy_for_gradient(tensor) for tensor in inputs)
    compiled_function = torch.compile(
        function,
        backend="inductor",
        fullgraph=True,
        dynamic=False,
    )
    eager_output = function(*eager_inputs)
    compiled_output = compiled_function(*compiled_inputs)
    torch.manual_seed(0xBAD5EED)
    cotangent = torch.randn_like(eager_output)
    eager_output.backward(cotangent)
    compiled_output.backward(cotangent)
    metrics: dict[str, dict[str, float]] = {}
    for name, eager_input, compiled_input in zip(
        names,
        eager_inputs,
        compiled_inputs,
        strict=True,
    ):
        if eager_input.grad is None or compiled_input.grad is None:
            raise RuntimeError(f"{name} did not produce a gradient")
        metrics[name] = gradient_metrics(eager_input.grad, compiled_input.grad)
    return {
        "forward_maximum_absolute": (eager_output - compiled_output).abs().max().item(),
        "gradients": metrics,
    }


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=10)
    parser.add_argument("--length", type=int, default=257)
    parser.add_argument("--heads", type=int, default=13)
    parser.add_argument("--head-width", type=int, default=37)
    parser.add_argument("--residual-width", type=int, default=263)
    parser.add_argument("--standard-attention", action="store_true")
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("this reproducer requires CUDA")
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(0xC0FFEE)
    batch = arguments.batch
    length = arguments.length
    heads = arguments.heads
    head_width = arguments.head_width
    residual_width = arguments.residual_width
    attention_width = heads * head_width
    residual = torch.randn((batch, length, residual_width), device="cuda")
    payload = torch.randn((batch, heads, length, head_width), device="cuda")
    offset = torch.randn((batch, length, heads, head_width), device="cuda")
    content_weight = torch.empty(
        (3 * attention_width, 2 * residual_width),
        device="cuda",
    )
    content_bias = torch.empty(3 * attention_width, device="cuda")
    torch.nn.init.kaiming_uniform_(content_weight, a=math.sqrt(5.0))
    torch.nn.init.uniform_(
        content_bias,
        -1.0 / math.sqrt(2 * residual_width),
        1.0 / math.sqrt(2 * residual_width),
    )
    harmonic_amplitude = torch.randn(heads, device="cuda")
    harmonic_offset = torch.randn(heads, device="cuda")

    if arguments.standard_attention:
        shared_function = shared_offset_standard_source
        distinct_function = distinct_offset_standard_source
        shared_inputs = (residual, offset, content_weight, content_bias)
        shared_names = (
            "residual",
            "shared_offset",
            "content_weight",
            "content_bias",
        )
        distinct_inputs = (
            residual,
            offset.clone(),
            offset.clone(),
            offset.clone(),
            content_weight,
            content_bias,
        )
        distinct_names = (
            "residual",
            "query_offset",
            "key_offset",
            "value_offset",
            "content_weight",
            "content_bias",
        )
    else:
        shared_function = shared_offset_source
        distinct_function = distinct_offset_source
        shared_inputs = (
            residual,
            payload,
            offset,
            content_weight,
            content_bias,
            harmonic_amplitude,
            harmonic_offset,
        )
        shared_names = (
            "residual",
            "payload",
            "shared_offset",
            "content_weight",
            "content_bias",
            "harmonic_amplitude",
            "harmonic_offset",
        )
        distinct_inputs = (
            residual,
            payload,
            offset.clone(),
            offset.clone(),
            offset.clone(),
            content_weight,
            content_bias,
            harmonic_amplitude,
            harmonic_offset,
        )
        distinct_names = (
            "residual",
            "payload",
            "query_offset",
            "key_offset",
            "value_offset",
            "content_weight",
            "content_bias",
            "harmonic_amplitude",
            "harmonic_offset",
        )
    eager_shared = shared_function(*shared_inputs)
    eager_distinct = distinct_function(*distinct_inputs)
    result = {
        "configuration": {
            "batch": batch,
            "head_width": head_width,
            "heads": heads,
            "length": length,
            "residual_width": residual_width,
            "standard_attention": arguments.standard_attention,
        },
        "eager_shared_vs_distinct_maximum_absolute": (eager_shared - eager_distinct)
        .abs()
        .max()
        .item(),
        "shared": compare(shared_function, shared_names, shared_inputs),
        "distinct": compare(distinct_function, distinct_names, distinct_inputs),
        "torch": torch.__version__,
    }
    torch.cuda.synchronize()
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
