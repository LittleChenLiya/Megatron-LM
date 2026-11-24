# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Unit tests for the activation-strategy runtime on a small owner module."""

import copy

import pytest
import torch
from torch import nn

from megatron.core.activation_policy import (
    CheckpointStrategy,
    CheckpointWithoutOutputStrategy,
    Event,
    has_strategy,
    install_activation_strategies,
    installed_strategies,
)
from megatron.core.activation_policy import runtime as runtime_module
from megatron.core.tensor_parallel.random import initialize_rng_tracker
from megatron.core.transformer.module import MegatronModule, _ModulePointHook
from tests.unit_tests.test_utilities import Utils


class _Owner(nn.Module):
    """norm -> linear branch -> residual add, the shape of a transformer sub-block."""

    def __init__(self, hidden=16):
        super().__init__()
        self.norm = nn.LayerNorm(hidden)
        self.linear = nn.Linear(hidden, hidden)
        self.training = True

    def _bda(self, branch_out, residual):
        return branch_out + residual

    def forward(self, x):
        normed = self.norm(x)
        branch = self.linear(normed)
        return self._bda(branch, x)


def _run(owner, x):
    x = x.detach().clone().requires_grad_(True)
    out = owner(x)
    out.sum().backward()
    grads = {n: p.grad.detach().clone() for n, p in owner.named_parameters()}
    return out.detach(), x.grad.detach(), grads


@pytest.fixture
def parallel_state():
    Utils.initialize_model_parallel()
    initialize_rng_tracker(force_reset=True)
    yield
    Utils.destroy_model_parallel()


def _state(owner):
    return runtime_module._installed(owner).state


def _install(owner, *strategies):
    install_activation_strategies(owner, strategies)


def _recompute_norm(owner):
    return CheckpointWithoutOutputStrategy(owner.norm, Event(owner._bda, "enter"))


class TestInstall:
    def test_without_strategies_nothing_is_hooked(self):
        owner = _Owner()
        x = torch.randn(2, 16)
        torch.testing.assert_close(owner(x), owner.linear(owner.norm(x)) + x)
        assert installed_strategies(owner) == {}
        assert "_bda" not in owner.__dict__ and "forward" not in owner.norm.__dict__

    def test_method_points_are_hooked_transparently(self):
        owner = _Owner()
        bound = owner._bda
        _install(owner, CheckpointStrategy(owner._bda, impl="tensor_parallel"))
        hook = owner.__dict__["_bda"]
        # The hook stands for the bound method: the same point before and after install.
        assert hook == bound and hash(hook) == hash(bound)
        assert has_strategy(owner, owner._bda, CheckpointStrategy)
        assert has_strategy(owner, bound, CheckpointStrategy)
        assert owner._bda(torch.ones(2), torch.ones(2)).tolist() == [2.0, 2.0]
        runtime_module._uninstall(owner)
        assert "_bda" not in owner.__dict__

    def test_install_wraps_named_children_and_uninstall_restores(self):
        owner = _Owner()
        _install(owner, _recompute_norm(owner))
        assert "forward" in owner.norm.__dict__
        assert "forward" not in owner.linear.__dict__  # not observed
        runtime_module._uninstall(owner)
        assert "forward" not in owner.norm.__dict__
        assert installed_strategies(owner) == {}

    def test_points_given_by_name_are_rejected(self):
        owner = _Owner()
        with pytest.raises(TypeError, match="child module or a method"):
            _install(owner, CheckpointStrategy("_bda", impl="tensor_parallel"))

    def test_deepcopy_remaps_owner(self):
        owner = _Owner()
        _install(owner, _recompute_norm(owner))
        clone = copy.deepcopy(owner)
        wrapper = clone.norm.__dict__["forward"]
        assert wrapper.owner is clone and wrapper.module is clone.norm

    def test_deepcopy_of_child_alone_gets_plain_forward(self):
        owner = _Owner()
        _install(owner, _recompute_norm(owner))
        norm = copy.deepcopy(owner.norm)
        assert not isinstance(norm.__dict__["forward"], _ModulePointHook)
        x = torch.randn(2, 16)
        assert torch.equal(norm(x), owner.norm(x))

    def test_uninstall_restores_instance_forward(self):
        owner = _Owner()
        patched = owner.norm.forward
        owner.norm.forward = patched
        _install(owner, _recompute_norm(owner))
        runtime_module._uninstall(owner)
        assert owner.norm.__dict__["forward"] is patched

    def test_conflicting_strategies_raise(self):
        owner = _Owner()
        with pytest.raises(ValueError):
            _install(owner, _recompute_norm(owner), CheckpointStrategy(owner.norm))

    def test_install_replaces_previous_strategies(self):
        owner = _Owner()
        _install(owner, _recompute_norm(owner))
        install_activation_strategies(owner, [CheckpointStrategy(owner.linear)])
        assert "forward" not in owner.norm.__dict__
        assert "forward" in owner.linear.__dict__
        assert list(installed_strategies(owner)) == [owner.linear]


@pytest.mark.usefixtures("parallel_state")
class TestPolicies:
    def _reference(self, x):
        torch.manual_seed(0)
        owner = _Owner().cuda()
        return owner, _run(owner, x)

    def test_recompute_releases_output_and_matches(self):
        x = torch.randn(8, 4, 16, device="cuda")
        owner, (ref_out, ref_dx, ref_grads) = self._reference(x)

        _install(owner, _recompute_norm(owner))
        for p in owner.parameters():
            p.grad = None

        seen = {}
        original = owner.norm.__dict__["forward"].forward

        def spy(*args, **kwargs):
            out = original(*args, **kwargs)
            seen.setdefault("out", out)
            return out

        owner.norm.__dict__["forward"].forward = spy
        xi = x.detach().clone().requires_grad_(True)
        out = owner(xi)
        # The norm output was released when the branch output reached the residual add.
        assert seen["out"].untyped_storage().size() == 0
        out.sum().backward()

        assert torch.equal(out.detach(), ref_out)
        assert torch.equal(xi.grad, ref_dx)
        for name, grad in ref_grads.items():
            assert torch.equal(dict(owner.named_parameters())[name].grad, grad), name
        assert not _state(owner).pending

    def test_checkpoint_with_tensor_kwargs_matches(self):
        class KwOwner(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(16, 16)

            def _branch(self, x, *, scale, mode):
                assert mode == "mul"
                return self.linear(x) * scale

            def forward(self, x, scale):
                return self._branch(x, scale=scale, mode="mul")

        torch.manual_seed(0)
        owner = KwOwner().cuda()
        x = torch.randn(4, 16, device="cuda", requires_grad=True)
        scale = torch.randn(4, 16, device="cuda", requires_grad=True)
        owner(x, scale).sum().backward()
        ref = (x.grad.clone(), scale.grad.clone(), owner.linear.weight.grad.clone())
        x.grad = scale.grad = owner.linear.weight.grad = owner.linear.bias.grad = None

        install_activation_strategies(
            owner, [CheckpointStrategy(owner._branch, impl="tensor_parallel")]
        )
        owner(x, scale).sum().backward()
        assert torch.equal(x.grad, ref[0])
        assert torch.equal(scale.grad, ref[1])
        assert torch.equal(owner.linear.weight.grad, ref[2])


class _Config:
    """The part of a config ``MegatronModule`` reads."""


class _Layer(MegatronModule):
    """A Megatron module that declares its strategies instead of installing them."""

    def __init__(self, recompute: bool):
        super().__init__(_Config())
        self.recompute = recompute
        self.linear = nn.Linear(16, 16)

    def activation_strategies(self):
        if not self.recompute:
            return []
        return [CheckpointStrategy(self.linear, impl="tensor_parallel")]

    def forward(self, x):
        return self.linear(x)


class _Subclass(_Layer):
    def __init__(self, recompute: bool):
        super().__init__(recompute)
        self.extra = nn.Identity()


class _StandIn(_Layer):
    """Builds only part of the layer, bypassing ``_Layer.__init__``."""

    def __init__(self):
        MegatronModule.__init__(self, _Config())
        self.recompute = True
        self.linear = nn.Linear(16, 16)


class TestMegatronModuleInstall:
    def test_default_module_installs_nothing(self):
        module = MegatronModule(_Config())
        assert installed_strategies(module) == {}

    def test_strategies_install_after_construction(self):
        layer = _Layer(recompute=True)
        assert has_strategy(layer, layer.linear, CheckpointStrategy)
        assert installed_strategies(_Layer(recompute=False)) == {}

    def test_subclass_inherits_strategies(self):
        layer = _Subclass(recompute=True)
        assert has_strategy(layer, layer.linear, CheckpointStrategy)

    def test_stand_in_that_bypasses_the_constructor_gets_none(self):
        assert installed_strategies(_StandIn()) == {}
