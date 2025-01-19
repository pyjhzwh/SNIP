from typing import Any, Dict, List, Optional
from enum import Enum

import torch


FPX_TYPE = {
    "fp8_e4m3": [4, 3],
    "fp8_e5m2": [5, 2],
    "fp8_e3m4": [3, 4],
    # "fp8_e2m5": [2, 5],
    "fp9_e5m3": [5, 3],
    "fp9_e4m4": [4, 4],
    "fp6_e3m2": [3, 2],
    "fp6_e2m3": [2, 3],
    "fp4_e2m1": [2, 1],
    # "fp4_e1m2": [1, 2],  #e1m2 known to have issues
}


class QGran(Enum):
    tensorwise = 0
    rowwise = 1
    blockwise = 2  # NxN block
    tilewise = 3  # 1xN tile


class FPXConfig:
    def __init__(
        self,
        bits: int,
        fpx_format: str,
        quant_granularity: QGran = QGran.tensorwise,
        BLOCK_SIZE: int = 128,
    ):
        self.bits = bits
        self.fpx_format = fpx_format
        self.quant_granularity = quant_granularity
        self.BLOCK_SIZE = BLOCK_SIZE  # works for blockwise and tilewise
        # only support dynamic scale now

    def __repr__(self) -> str:
        return f"{self.fpx_format}.{self.quant_granularity}"

    def __eq__(self, other):
        if isinstance(other, FPXConfig):
            return (
                self.bits == other.bits
                and self.fpx_format == other.fpx_format
                and self.quant_granularity == other.quant_granularity
                and self.BLOCK_SIZE == other.BLOCK_SIZE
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


def prepare_fpx_configs() -> List[List[List[FPXConfig]]]:
    """Prepare the list of FPXConfigs for each GEMM in the model."""
    # for every single layer, we assume the following:
    # 1. each quantization in this layer must use the same number of bits
    # 2. each quantization in this layer must use the same rowwise or tensorwise
    # 3. each quantization in this layer can have different formats
    # 4. for the same number of bits and rowwise/tensorwise, different formats has the same efficiency cost
    # number of bits, tensorwise(False) or rowwise(True), fpx format
    tensorwise_layer_configs = [
        [8, QGran.tensorwise, ["fp8_e4m3", "fp8_e3m4"]],
        [4, QGran.tensorwise, ["fp4_e2m1"]],
    ]
    fwd_x_configs = [
        [8, QGran.tilewise, ["fp8_e3m4"]],
        # [6, QGran.tilewise, ["fp6_e3m2"]],
        [4, QGran.tilewise, ["fp4_e2m1"]],
    ]
    fwd_w_configs = [
        [8, QGran.blockwise, ["fp8_e3m4"]],
        # [6, QGran.blockwise, ["fp6_e3m2"]],
        [4, QGran.blockwise, ["fp4_e2m1"]],
    ]
    bwd_layer_configs = [
        [8, QGran.tilewise, ["fp8_e4m3"]],
        # [6, QGran.tilewise, ["fp6_e3m2"]],
        [4, QGran.tilewise, ["fp4_e2m1"]],
    ]

    fpx_configs = []  # [None for _ in range(fwd_tensor_nums+bwd_tensor_nums)],

    # fwd: x, w
    fpx_configs.append(
        [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in fwd_x_configs
            for fpx_format in layer_config[2]
        ]
    )
    fpx_configs.append(
        [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in fwd_w_configs
            for fpx_format in layer_config[2]
        ]
    )
    # for bwd: grad_out
    fpx_configs.append(
        [
            FPXConfig(layer_config[0], fpx_format, layer_config[1])
            for layer_config in bwd_layer_configs
            for fpx_format in layer_config[2]
        ]
    )

    return fpx_configs
