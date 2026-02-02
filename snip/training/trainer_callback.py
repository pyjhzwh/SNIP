import torch
from transformers import TrainerCallback, LlamaForCausalLM
from transformers.trainer_pt_utils import get_parameter_names
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
import os


# create a trainer callback to dump the loss_error_meta every step
class DumpEstErrorMetaCallback(TrainerCallback):
    def __init__(
        self,
        estimate_quant_error=False,
        collect_optimizer_stats=False,
        loss_error_meta=None,
    ):
        super().__init__()
        self.collect_optimizer_stats = collect_optimizer_stats
        self.estimate_quant_error = estimate_quant_error
        self.loss_error_meta = loss_error_meta

    def on_step_end(self, args, state, control, **kwargs):
        if self.estimate_quant_error:
            # process loss_err_meta["wgrad2weight_err_frac"], only add wgrad2weight_err_frac to the layer with name in loss_err_meta
            if self.collect_optimizer_stats:
                model = kwargs["model"]
                decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
                decay_parameters = [
                    name for name in decay_parameters if "bias" not in name
                ]
                optimizer_grouped_parameters_name = [
                    [
                        n
                        for n, p in model.named_parameters()
                        if (n in decay_parameters and p.requires_grad)
                    ],
                    [
                        n
                        for n, p in model.named_parameters()
                        if (n not in decay_parameters and p.requires_grad)
                    ],
                ]
                for group_i, group in enumerate(optimizer_grouped_parameters_name):
                    for name_i, name in enumerate(group):
                        name_strs = name.split(".")[:-1]  # remove the .weight or .bias
                        if isinstance(model, LlamaForCausalLM):
                            # model_roi = model.model.layers
                            # remove the model.layers from key
                            name_strs = name_strs[2:]
                        key = ".".join(name_strs)
                        if key in self.loss_error_meta.keys():
                            self.loss_error_meta[key]["wgrad2weight_err_frac"] = (
                                self.loss_error_meta["wgrad2weight_err_frac"][group_i][
                                    name_i
                                ]
                            )
                self.loss_error_meta.pop("wgrad2weight_err_frac")
            cur_step = state.global_step
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_initialized()
                else 0
            )
            stats_dir = os.path.join(args.output_dir, "loss_error_meta")
            os.makedirs(stats_dir, exist_ok=True)
            name = f"r{rank}_s{cur_step}.pt"
            torch.save(
                self.loss_error_meta,
                os.path.join(stats_dir, name),
            )
            # clear the loss_error_meta for next step
            self.loss_error_meta = {}
