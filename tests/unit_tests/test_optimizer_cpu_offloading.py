# Copyright (c) 2025, NVIDIA CORPORATION. All rights reserved.
import random
from copy import deepcopy

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import SGD, Adam

try:
    from transformer_engine.pytorch.optimizers import FusedAdam as GPUAdam
    from transformer_engine.pytorch.optimizers import FusedSGD as GPUSGD
except:
    # Handle environment where transformer_engine is not installed
    from torch.optim import SGD as GPUSGD
    from torch.optim import Adam as GPUAdam

from megatron.core.optimizer.cpu_offloading import HybridDeviceOptimizer


@pytest.mark.parametrize('overlap', [False, True])
@pytest.mark.parametrize('fp32_update', [False, True])
@pytest.mark.parametrize('pin_state', [False, True])
def test_cpu_optimizer_state_pinning(overlap, fp32_update, pin_state):
    """Pin lazy and restored state without reallocating it on every update."""
    param = torch.nn.Parameter(torch.ones(16, device='cuda', dtype=torch.bfloat16))
    optimizer = HybridDeviceOptimizer(
        [param],
        cpu_optimizer_cls=Adam,
        gpu_optimizer_cls=GPUAdam,
        offload_fraction=1.0,
        pin_cpu_grads=False,
        pin_cpu_optimizer_state=pin_state,
        param_update_in_fp32=fp32_update,
        overlap_cpu_optimizer_d2h_h2d=overlap,
        fused=True,
        lr=1e-3,
    )
    reference_param = torch.nn.Parameter(
        torch.ones(16, dtype=torch.float32 if fp32_update else torch.bfloat16)
    )
    reference = Adam([reference_param], fused=True, lr=1e-3)
    reference_param.grad = torch.ones_like(reference_param)
    assert not optimizer.state
    param.grad = torch.ones_like(param)
    optimizer.step()
    reference.step()
    for key in ('step', 'exp_avg', 'exp_avg_sq'):
        assert optimizer.state[param][key].is_pinned() == pin_state

    moments = [optimizer.state[param][key] for key in ('exp_avg', 'exp_avg_sq')]
    optimizer.step()
    reference.step()
    for key, moment in zip(('exp_avg', 'exp_avg_sq'), moments):
        assert optimizer.state[param][key] is moment
        torch.testing.assert_close(moment, reference.state[reference_param][key])
    torch.testing.assert_close(optimizer.gpu_params_map_cpu_copy[param], reference_param)

    # Load non-pinned checkpoint state, preserving values and the requested policy.
    checkpoint = optimizer.state_dict()
    expected = {}
    for state in checkpoint['state'].values():
        for key in ('step', 'exp_avg', 'exp_avg_sq'):
            expected[key] = state[key].clone()
            state[key] = state[key].to('cuda')
    optimizer.load_state_dict(checkpoint)
    for key, value in expected.items():
        restored = optimizer.state[param][key]
        assert restored.device.type == 'cpu'
        assert restored.is_pinned() == pin_state
        torch.testing.assert_close(restored, value)

    # Replaced moments must be pinned after the next CPU update too.
    cpu_optimizer = optimizer.cpu_optimizers[0]
    cpu_param = optimizer.gpu_params_map_cpu_copy[param]
    replacement = torch.zeros(cpu_param.shape, dtype=cpu_param.dtype, device='cpu')
    cpu_optimizer.state[cpu_param]['exp_avg'] = replacement
    param.grad = torch.ones_like(param)
    optimizer.step()
    assert optimizer.state[param]['exp_avg'].is_pinned() == pin_state
    if not pin_state:
        assert optimizer.state[param]['exp_avg'] is replacement
    if fp32_update:
        assert optimizer.state[param]['master_param'] is cpu_param


@pytest.mark.parametrize('offload_fraction', [0.0, 0.5, 1.0])
def test_hybrid_restore_native_fp32(offload_fraction):
    """Restore mixed weights before loading the model, then match uninterrupted training."""

    def build():
        # At 50% offload each device owns one native FP32 and one BF16 parameter.
        params = [
            nn.Parameter(torch.ones(16, device='cuda', dtype=dtype))
            for dtype in (torch.float32, torch.bfloat16) * 2
        ]
        optimizer = HybridDeviceOptimizer(
            params,
            cpu_optimizer_cls=Adam,
            gpu_optimizer_cls=Adam,
            offload_fraction=offload_fraction,
            param_update_in_fp32=True,
            overlap_cpu_optimizer_d2h_h2d=False,
            fused=True,
            lr=0.01,
        )
        return params, optimizer

    def step(params, optimizer, gradient):
        for param in params:
            param.grad = torch.full_like(param, gradient)
        optimizer.step()

    params, optimizer = build()
    step(params, optimizer, 0.25)
    restored, resumed = build()
    resumed.load_state_dict(deepcopy(optimizer.state_dict()))

    for param, other in zip(params, restored):
        owner = resumed.param_to_inner_param[other]
        assert torch.equal(owner, optimizer.param_to_inner_param[param])
        assert resumed.state[other]['exp_avg'].device == owner.device

    step(params, optimizer, -0.5)
    step(restored, resumed, -0.5)
    for param, other in zip(params, restored):
        assert torch.equal(param, other)
        for key in ('master_param', 'exp_avg', 'exp_avg_sq', 'step'):
            assert torch.equal(optimizer.state[param][key], resumed.state[other][key])


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x


class BigNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 2048)
        self.fc2 = nn.Linear(2048, 8192)
        self.fc3 = nn.Linear(8192, 2048)
        self.fc4 = nn.Linear(2048, 100)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)  # flatten all dimensions except batch
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.fc4(x)
        return x


def setup_seed(seed):
    random.seed(seed)  # Set Python's built-in random seed
    np.random.seed(seed)  # Set NumPy's random seed
    torch.manual_seed(seed)  # Set PyTorch's CPU seed
    torch.cuda.manual_seed(seed)  # Set PyTorch's GPU seed (if using CUDA)
    torch.cuda.manual_seed_all(seed)  # Set seed for all GPUs
    torch.backends.cudnn.deterministic = True  # Ensure deterministic behavior
    torch.backends.cudnn.benchmark = False  # Disable auto-tuner for reproducibility


@pytest.mark.skipif(
    torch.__version__ < '2.3.0',
    reason=(
        "Requires PyTorch 2.3.0 or higher, lower versions of pytorch have "
        "misaligned optimizer accuracy for CPU and GPU."
    ),
)
@pytest.mark.parametrize('n_steps', [1, 10])
@pytest.mark.parametrize('overlap_cpu_optimizer_d2h_h2d', [False, True])
@pytest.mark.parametrize('offload_fraction', [0, 0.5, 1.0])
@pytest.mark.parametrize('optimizer', ['sgd', 'adam'])
@pytest.mark.parametrize('with_param_groups', [False, True])
def test_multi_device_hybrid_optimizer(
    with_param_groups, optimizer, offload_fraction, overlap_cpu_optimizer_d2h_h2d, n_steps
):
    setup_seed(42)
    net1 = Net().cuda()
    net2 = Net().cuda()
    net2.load_state_dict(net1.state_dict())
    base_lr = 1e-3
    params = list(net1.parameters())
    ref_params = list(net2.parameters())
    if with_param_groups:
        param_groups = [
            {"params": params[: len(params) // 2], "wd_mult": 1.0, "lr_mult": 1e-4},
            {"params": params[len(params) // 2 :], "wd_mult": 0.0, "lr_mult": 2e-4},
        ]
        params = param_groups
        ref_param_groups = [
            {"params": ref_params[: len(ref_params) // 2], "wd_mult": 1.0, "lr_mult": 1e-4},
            {"params": ref_params[len(ref_params) // 2 :], "wd_mult": 0.0, "lr_mult": 2e-4},
        ]
        ref_params = ref_param_groups

    if optimizer == 'adam':
        cls_kwargs = dict(cpu_optimizer_cls=Adam, gpu_optimizer_cls=GPUAdam)
    else:
        cls_kwargs = dict(cpu_optimizer_cls=SGD, gpu_optimizer_cls=GPUSGD)

    hdo = HybridDeviceOptimizer(
        params,
        offload_fraction=offload_fraction,
        lr=base_lr,
        overlap_cpu_optimizer_d2h_h2d=overlap_cpu_optimizer_d2h_h2d,
        **cls_kwargs,
    )

    ref_optimizer = cls_kwargs['gpu_optimizer_cls'](ref_params, lr=base_lr)

    # 1. run step on optimizer, make sure there is state generated
    assert len(hdo.state_dict()["state"]) == 0  # state is empty
    input = torch.randn(1, 3, 32, 32).cuda()
    output = net1(input)
    output.sum().backward()
    hdo.step()
    output = net2(input)
    output.sum().backward()
    ref_optimizer.step()
    # PyTorch SGD will not generate state
    if optimizer != 'sgd':
        assert len(hdo.state_dict()["state"]) != 0

    # 2. check the state is on right device
    if optimizer == 'adam':
        first_param_id = hdo.state_dict()["param_groups"][0]["params"][0]
        last_param_id = hdo.state_dict()["param_groups"][-1]["params"][-1]
        if offload_fraction > 0:
            assert not hdo.state_dict()["state"][first_param_id]["exp_avg"].is_cuda
        if offload_fraction < 1:
            assert hdo.state_dict()["state"][last_param_id]["exp_avg"].is_cuda

    # 3. check parameters allclose
    for _ in range(1, n_steps):
        input = torch.randn(1, 3, 32, 32).cuda()
        output = net1(input)
        output.sum().backward()
        hdo.step()
        output = net2(input)
        output.sum().backward()
        ref_optimizer.step()

    params = net1.state_dict()
    ref_params = net2.state_dict()
    for k, v in params.items():
        assert (v.isnan() == ref_params[k].isnan()).all()
        torch.nan_to_num_(v, 0)
        torch.nan_to_num_(ref_params[k], 0)
        assert torch.allclose(
            v, ref_params[k], atol=1e-03
        ), f"Weight {k} value mismatch, max error: {(v - ref_params[k]).abs().max()}"


@pytest.mark.skipif(
    torch.__version__ < '2.3.0',
    reason=(
        "Requires PyTorch 2.3.0 or higher, lower versions of pytorch have "
        "misaligned optimizer accuracy for CPU and GPU."
    ),
)
@pytest.mark.parametrize('n_steps', [1, 10])
@pytest.mark.parametrize('offload_fraction', [1, 0.5, 0])
@pytest.mark.parametrize('optimizer', ['adam', 'sgd'])
@pytest.mark.parametrize('with_param_groups', [False, True])
def test_overlap_cpu_optimizer_d2h_h2d_sync_correctness(
    with_param_groups, optimizer, offload_fraction, n_steps
):
    setup_seed(42)
    net1 = BigNet().cuda()
    net2 = BigNet().cuda()
    net2.load_state_dict(net1.state_dict())
    base_lr = 1e-3
    params = list(net1.parameters())
    ref_params = list(net2.parameters())
    if with_param_groups:
        param_groups = [
            {"params": params[: len(params) // 2], "wd_mult": 1.0, "lr_mult": 1e-4},
            {"params": params[len(params) // 2 :], "wd_mult": 0.0, "lr_mult": 2e-4},
        ]
        params = param_groups
        ref_param_groups = [
            {"params": ref_params[: len(ref_params) // 2], "wd_mult": 1.0, "lr_mult": 1e-4},
            {"params": ref_params[len(ref_params) // 2 :], "wd_mult": 0.0, "lr_mult": 2e-4},
        ]
        ref_params = ref_param_groups

    if optimizer == 'adam':
        cls_kwargs = dict(cpu_optimizer_cls=Adam, gpu_optimizer_cls=GPUAdam)
    else:
        cls_kwargs = dict(cpu_optimizer_cls=SGD, gpu_optimizer_cls=GPUSGD)

    hdo = HybridDeviceOptimizer(
        params,
        offload_fraction=offload_fraction,
        lr=base_lr,
        overlap_cpu_optimizer_d2h_h2d=True,
        **cls_kwargs,
    )

    ref_optimizer = cls_kwargs['gpu_optimizer_cls'](ref_params, lr=base_lr)

    # 1. run step on optimizer, make sure there is state generated
    assert len(hdo.state_dict()["state"]) == 0  # state is empty
    input = torch.randn(1, 3, 32, 32).cuda()
    output = net1(input)
    output.sum().backward()
    hdo.step()
    output = net2(input)
    output.sum().backward()
    ref_optimizer.step()
    # PyTorch SGD will not generate state
    if optimizer != 'sgd':
        assert len(hdo.state_dict()["state"]) != 0

    # 2. check the state is on right device
    if optimizer == 'adam':
        first_param_id = hdo.state_dict()["param_groups"][0]["params"][0]
        last_param_id = hdo.state_dict()["param_groups"][-1]["params"][-1]
        if offload_fraction > 0:
            assert not hdo.state_dict()["state"][first_param_id]["exp_avg"].is_cuda
        if offload_fraction < 1:
            assert hdo.state_dict()["state"][last_param_id]["exp_avg"].is_cuda

    inputs = [torch.randn(1, 3, 32, 32).cuda() for _ in range(1, n_steps)]
    for i in range(1, n_steps):
        output = net1(inputs[i - 1])
        output.sum().backward()
        hdo.step()

    for i in range(1, n_steps):
        output = net2(inputs[i - 1])
        output.sum().backward()
        ref_optimizer.step()

    params = net1.state_dict()
    ref_params = net2.state_dict()
    for k, v in params.items():
        assert (v.isnan() == ref_params[k].isnan()).all()
        torch.nan_to_num_(v, 0)
        torch.nan_to_num_(ref_params[k], 0)
        assert torch.allclose(
            v, ref_params[k], atol=1e-03
        ), f"Weight {k} value mismatch, max error: {(v - ref_params[k]).abs().max()}"
