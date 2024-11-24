from typing import Any, Dict, List, Optional

import torch


class FPXConfig:
    def __init__(
        self,
        bits: int,
        fpx_format: str,
        rowwise_quant: bool = False,
    ):
        self.bits = bits
        self.fpx_format = fpx_format
        self.rowwise_quant = rowwise_quant
        # only support dynamic scale now

    def __repr__(self) -> str:
        return f"{self.fpx_format}.{self.rowwise_quant}"

    def __eq__(self, other):
        if isinstance(other, FPXConfig):
            return (
                self.bits == other.bits
                and self.fpx_format == other.fpx_format
                and self.rowwise_quant == other.rowwise_quant
            )
        return False


all_fp8_formats = [
    "fp8_e4m3",
    "fp8_e5m2",
    "fp8_e3m4",
    "fp8_e2m5",
    "fp4_e2m1",
    # "fp4_e1m2",
]


def prepare_fpx_configs(
    use_bias=False,
) -> List[List[List[FPXConfig]]]:
    """Prepare the list of FPXConfigs for each GEMM in the model."""
    # for every single layer, we assume the following:
    # 1. each quantization in this layer must use the same number of bits
    # 2. each quantization in this layer must use the same rowwise or tensorwise
    # 3. each quantization in this layer can have different formats
    # 4. for the same number of bits and rowwise/tensorwise, different formats has the same efficiency cost
    # number of bits, tensorwise(False) or rowwise(True), fpx format
    tensorwise_layer_configs = [
        [8, False, ["fp8_e4m3", "fp8_e3m4"]],
        [4, False, ["fp4_e2m1"]],
    ]
    fwd_layer_configs = [
        [8, True, ["fp8_e4m3", "fp8_e3m4"]],
        [4, True, ["fp4_e2m1"]],
    ]
    bwd_layer_configs = [
        [8, True, ["fp8_e5m2", "fp8_e4m3"]],
        [4, True, ["fp4_e2m1"]],
    ]

    fwd_tensor_nums = 2 + int(use_bias)
    bwd_tensor_nums = 1
    fpx_configs = [
        [None for _ in range(fwd_tensor_nums)],
        [None for _ in range(bwd_tensor_nums)],
    ]

    # fwd: x, w, (b)
    for j in range(2):
        fpx_configs[0][j] = [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in fwd_layer_configs
            for fpx_format in layer_config[2]
        ]
    # for fwd: b, use tensorwise quantization
    if use_bias:
        fpx_configs[0][2] = [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in tensorwise_layer_configs
            for fpx_format in layer_config[2]
        ]
    # for bwd: grad_out
    for j in range(bwd_tensor_nums):
        fpx_configs[1][j] = [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in bwd_layer_configs
            for fpx_format in layer_config[2]
        ]

    return fpx_configs


def unpack_fpx_configs(
    fpx_configs: Optional[List[FPXConfig]] = None, num_gemms=1
) -> List[List[FPXConfig]]:
    """Unpack FPX configs"""
    init_fpx_configs = [
        [FPXConfig(8, "fp8_e4m3", True) for _ in range(num_gemms * 2)],
        [FPXConfig(8, "fp8_e4m3", True) for _ in range(num_gemms)],
    ]

    if fpx_configs is None:
        return init_fpx_configs
    i = 0
    while i < min(len(fpx_configs), len(init_fpx_configs[0])):
        init_fpx_configs[0][i] = fpx_configs[i]
        i += 1
    while i < len(fpx_configs):
        init_fpx_configs[1][i - len(init_fpx_configs[0])] = fpx_configs[i]
        i += 1

    return init_fpx_configs
