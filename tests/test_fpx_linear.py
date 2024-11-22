import torch
from quant_framework.module.fpx_linear import FPXLinear
import pytest

import torch.nn as nn


class TestFPXLinear:

    def setup_method(self, method):
        self.in_features = 10
        self.out_features = 5
        self.batch_size = 2

        self.linear = nn.Linear(self.in_features, self.out_features).cuda()
        self.fpx_linear = FPXLinear(
            self.in_features, self.out_features, fpx=False
        ).cuda()

        # Ensure both layers have the same weights and bias
        self.fpx_linear.weight.data = self.linear.weight.data.clone()
        self.fpx_linear.bias.data = self.linear.bias.data.clone()

    def test_forward(self):
        inp = torch.randn(self.batch_size, self.in_features).cuda()

        linear_output = self.linear(inp)
        fpx_linear_output = self.fpx_linear(inp)

        assert torch.allclose(linear_output, fpx_linear_output), "Outputs do not match!"

    def test_backward(self):
        inp = torch.randn(self.batch_size, self.in_features).cuda()
        grad_output = torch.randn(self.batch_size, self.out_features).cuda()

        linear_output = self.linear(inp)
        fpx_linear_output = self.fpx_linear(inp)

        linear_output.backward(grad_output)
        fpx_linear_output.backward(grad_output)

        assert torch.allclose(
            self.linear.weight.grad, self.fpx_linear.weight.grad
        ), "Weight gradients do not match!"
        assert torch.allclose(
            self.linear.bias.grad, self.fpx_linear.bias.grad
        ), "Bias gradients do not match!"


if __name__ == "__main__":
    pytest.main([__file__])
