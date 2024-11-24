import torch
from transformers import TrainerCallback
import os


# create a trainer callback to dump the loss_error_meta every step
class DumpEstErrorMetaCallback(TrainerCallback):
    def __init__(
        self,
        estimate_quant_error=False,
        loss_error_meta=None,
    ):
        super().__init__()
        self.estimate_quant_error = estimate_quant_error
        self.loss_error_meta = loss_error_meta

    def on_step_end(self, args, state, control, **kwargs):
        if self.estimate_quant_error:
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
