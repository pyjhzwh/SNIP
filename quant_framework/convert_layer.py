import torch
from torch import nn
import transformers
from transformers import GPT2LMHeadModel, LlamaForCausalLM
from quant_framework.fpx.fpx_config import FPXConfig, QGran
from quant_framework.module.fpx_linear import FPXLinear


# https://discuss.pytorch.org/t/replacing-convs-modules-with-custom-convs-then-notimplementederror/17736
def replace_layer(module: nn.Module, full_name="", replaced_lst=[], **kwargs):
    for name, m in module.named_children():
        cur_name = name if full_name == "" else f"{full_name}.{name}"

        if isinstance(m, nn.Linear) or isinstance(m, transformers.pytorch_utils.Conv1D):
            # if torch.distributed.get_rank() == 0:
            #     print(f"Replacing layer: {cur_name}")
            new_kwargs = kwargs.copy()
            new_kwargs["name"] = cur_name
            # new_kwargs["fpx"] = kwargs["fpx"]
            # new_kwargs["estimate_quant_error"] = kwargs["estimate_quant_error"]
            # new_kwargs["loss_error_meta"] = kwargs["loss_error_meta"]
            if kwargs["fpx_configs"] is not None:
                new_kwargs["fpx_configs"] = kwargs["fpx_configs"][cur_name]
            elif kwargs["fp8_layer"] == "all" or kwargs["fp8_layer"] == cur_name:
                new_kwargs["fpx_configs"] = [
                    FPXConfig(8, "fp8_e4m3", QGran.tilewise),
                    FPXConfig(8, "fp8_e4m3", QGran.blockwise),
                    FPXConfig(8, "fp8_e4m3", QGran.tilewise),
                ]
            elif kwargs["fp6_layer"] == "all" or kwargs["fp6_layer"] == cur_name:
                new_kwargs["fpx_configs"] = [
                    FPXConfig(6, "fp6_e3m2", QGran.tilewise),
                    FPXConfig(6, "fp6_e3m2", QGran.blockwise),
                    FPXConfig(6, "fp6_e3m2", QGran.tilewise),
                ]
            elif kwargs["fp4_layer"] == "all" or kwargs["fp4_layer"] == cur_name:
                new_kwargs["fpx_configs"] = [
                    FPXConfig(4, "fp4_e2m1", QGran.tilewise),
                    FPXConfig(4, "fp4_e2m1", QGran.blockwise),
                    FPXConfig(4, "fp4_e2m1", QGran.tilewise),
                ]
            else:  # no fpx_configs, set fpx to False
                new_kwargs["fpx"] = False
                new_kwargs["fpx_configs"] = None
            new_kwargs.pop("fp8_layer", None)
            new_kwargs.pop("fp6_layer", None)
            new_kwargs.pop("fp4_layer", None)

            if isinstance(m, nn.Linear):
                new_kwargs["in_features"] = m.in_features
                new_kwargs["out_features"] = m.out_features
                new_kwargs["bias"] = m.bias
                new_kwargs["device"] = m.weight.device
                new_kwargs["dtype"] = m.weight.dtype
                dst_layer = FPXLinear(**new_kwargs)
                # copy weights and bias from m to dst_layer
                with torch.no_grad():
                    dst_layer.weight.copy_(m.weight)
                    if m.bias is not None:
                        dst_layer.bias.copy_(m.bias)
                setattr(module, name, dst_layer)
                replaced_lst.append(cur_name)
            elif isinstance(m, transformers.pytorch_utils.Conv1D):
                new_kwargs["in_features"] = m.nx
                new_kwargs["out_features"] = m.nf
                new_kwargs["bias"] = True  # use bias by default
                new_kwargs["device"] = m.weight.device
                new_kwargs["dtype"] = m.weight.dtype
                dst_layer = FPXLinear(**new_kwargs)
                # copy weights and bias from m to dst_layer
                with torch.no_grad():
                    dst_layer.weight.copy_(m.weight.transpose(0, 1))
                    dst_layer.bias.copy_(m.bias)
                setattr(module, name, dst_layer)
                replaced_lst.append(cur_name)

        elif len(list(m.children())) > 0:
            replace_layer(m, cur_name, replaced_lst, **kwargs)


def set_layer_fpx_False(module: nn.Module, full_name="", **kwargs):
    for name, m in module.named_children():
        cur_name = name if full_name == "" else f"{full_name}.{name}"

        if isinstance(m, FPXLinear):
            m.fpx = False
        elif len(list(m.children())) > 0:
            set_layer_fpx_False(m, cur_name, **kwargs)


def set_layer_fpx_True(module: nn.Module, full_name="", **kwargs):
    for name, m in module.named_children():
        cur_name = name if full_name == "" else f"{full_name}.{name}"

        if isinstance(m, FPXLinear):
            m.fpx = True
        elif len(list(m.children())) > 0:
            set_layer_fpx_True(m, cur_name, **kwargs)


def convert_model_to_fpx(
    model,
    fpx=False,
    fpx_config_file=None,
    estimate_quant_error=False,
    loss_error_meta=None,
    fp8_layer=None,
    fp6_layer=None,
    fp4_layer=None,
    **kwargs,
) -> None:

    if isinstance(model, GPT2LMHeadModel):
        model_roi = model.transformer.h
    elif isinstance(model, LlamaForCausalLM):
        model_roi = model.model.layers
    else:
        model_roi = model
    fpx_configs = None
    if fpx_config_file is not None:
        fpx_configs = torch.load(fpx_config_file)
    replaced_lst = []
    replace_layer(
        model_roi,
        replaced_lst=replaced_lst,
        fpx=fpx,
        fpx_configs=fpx_configs,
        estimate_quant_error=estimate_quant_error,
        loss_error_meta=loss_error_meta,
        fp8_layer=fp8_layer,
        fp6_layer=fp6_layer,
        fp4_layer=fp4_layer,
        **kwargs,
    )
    # print(f"Replaced layers: {replaced_lst}")
    # print(model)
    return
