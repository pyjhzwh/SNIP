import torch
from torch import nn
import transformers
from transformers import GPT2LMHeadModel
from quant_framework.fpx.fpx_config import FPXConfig
from quant_framework.module.fpx_linear import FPXLinear


# https://discuss.pytorch.org/t/replacing-convs-modules-with-custom-convs-then-notimplementederror/17736
def replace_layer(module: nn.Module, full_name="", replaced_lst=[], **kwargs):
    for name, m in module.named_children():
        cur_name = name if full_name == "" else f"{full_name}.{name}"

        if isinstance(m, nn.Linear) or isinstance(m, transformers.pytorch_utils.Conv1D):
            new_kwargs = {}
            new_kwargs["name"] = cur_name
            new_kwargs["fpx"] = kwargs["fpx"]
            new_kwargs["estimate_quant_error"] = kwargs["estimate_quant_error"]
            new_kwargs["loss_error_meta"] = kwargs["loss_error_meta"]
            if kwargs["fpx_configs"] is not None:
                new_kwargs["fpx_configs"] = kwargs["fpx_configs"][cur_name]
            else:
                new_kwargs["fpx_configs"] = [
                    FPXConfig(8, "fp8_e4m3", False) for _ in range(3)
                ]
                # [FPXConfig(8, "fp8_e4m3", False)],

            if isinstance(m, nn.Linear):
                new_kwargs["in_features"] = m.in_features
                new_kwargs["out_features"] = m.out_features
                new_kwargs["bias"] = m.bias
                new_kwargs["device"] = m.device
                new_kwargs["dtype"] = m.dtype
                dst_layer = FPXLinear(**new_kwargs)
                # copy weights and bias from m to dst_layer
                with torch.no_grad():
                    dst_layer.weight.copy_(m.weight)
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


def convert_model_to_fpx(
    model,
    fpx=False,
    fpx_config_file=None,
    estimate_quant_error=False,
    loss_error_meta=None,
) -> None:

    if isinstance(model, GPT2LMHeadModel):
        model_roi = model.transformer.h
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
    )
    # print(f"Replaced layers: {replaced_lst}")
    # print(model)
    return
