from typing import Optional, Set, Any, Generator
from contextlib import contextmanager
import torch
from abc import ABC, abstractmethod


# Refering to https://github.com/NVIDIA/TransformerEngine/blob/main/transformer_engine/pytorch/module/base.py
class FPXBaseModule(torch.nn.Module, ABC):
    """Base class for FPX modules"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.activation_dtype: Optional[torch.dtype] = None
        self.fpx = False
        self.fpx_configs = None

    # Names of attributes that can be set quickly (see __setattr__
    # method)
    _fast_setattr_names: Set[str] = {
        "activation_dtype",
        "fpx",
        "fpx_configs",
    }

    def __setattr__(self, name: str, value: Any) -> None:
        if name in FPXBaseModule._fast_setattr_names:
            # torch.nn.Module has a custom __setattr__ that handles
            # modules, parameters, and buffers. This is unnecessary
            # overhead when setting plain attrs.
            self.__dict__[name] = value
        else:
            # Default case
            super().__setattr__(name, value)

    def set_activation_dtype(self, inp: torch.Tensor) -> None:
        """Get activation data type for AMP."""
        # Native AMP (`torch.autocast`) gets highest priority
        if torch.is_autocast_enabled():
            self.activation_dtype = torch.get_autocast_gpu_dtype()
            return

        # All checks after this have already been performed once, thus skip
        if self.activation_dtype == inp.dtype:
            return

        dtype = inp.dtype
        for name, param in self.named_parameters():
            if param is not None:
                assert dtype == param.dtype, (
                    "Data types for parameters must match when outside of autocasted region. "
                    f" Found input dtype: {dtype} and {name!r} dtype: {param.dtype}"
                )
        self.activation_dtype = dtype

    @contextmanager
    def prepare_forward(
        self,
        inp: torch.Tensor,
        allow_non_contiguous: bool = False,
    ) -> Generator[None, None, None]:
        """Prepare forward pass by setting activation dtype."""
        assert inp.is_cuda, "Input must be on CUDA device"
        self.set_activation_dtype(inp)

        with torch.cuda.nvtx.range(self.__class__.__name__ + " forward"):
            if not allow_non_contiguous and not inp.is_contiguous():
                inp = inp.contiguous()
            yield inp

    @abstractmethod
    def forward(self):
        """Needs override."""
