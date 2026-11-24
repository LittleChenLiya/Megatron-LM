# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Activation strategies: what happens to a region's activations, one class per technique.

A module returns its strategies from ``MegatronModule.activation_strategies``, built from its
config, each naming the region it acts on; they are installed once the module is constructed.

The runtime knows nothing about recompute or offloading. For every call of a region it:

1. calls :meth:`Strategy.enter` of each active strategy (in order; it may replace the positional
   arguments);
2. runs the region through the first active *wrapping* strategy's :meth:`Strategy.run` (at most
   one strategy owns the call), or calls it directly;
3. calls :meth:`Strategy.exit` of each active strategy (it may replace the output);
4. fires the actions that strategies scheduled, with :meth:`RegionCall.on`, on this region's
   ``"enter"`` / ``"exit"`` event.

If the call raises, :meth:`Strategy.abort` of every strategy that entered runs instead of 3-4.

A strategy is shared by every call of its region; per-call data goes in ``call.data``. At install,
a region's strategies are ordered by :attr:`Strategy.order` (wrapping strategies first, in
precedence order: replay, then the exclusive recompute / checkpoint / full recompute; then the
non-wrapping ones in the given order, the offload exclusion last).

Actions are how one region acts at another region's boundary (release a recomputed output when
its consumer starts, commit an offload group when a later region returns). They fire in stages:
a lower :attr:`Action.stage` fires first, and :attr:`Action.lifo` stages fire newest first.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Callable, ClassVar, Hashable, Iterable, Literal, Optional

import torch

from megatron.core.activation_policy import runtime
from megatron.core.activation_policy.recompute import checkpointing as _checkpointing

# ---------------------------------------------------------------------------------------------
# Mechanisms (looked up on this module at call time, so tests can patch them here)
# ---------------------------------------------------------------------------------------------


def precision_aware_checkpoint(function, config, tp_group, /, *args, **kwargs):
    """The single call site of ``recompute.precision_aware_checkpoint`` for all strategies."""
    return _checkpointing.precision_aware_checkpoint(function, config, tp_group, *args, **kwargs)


# ---------------------------------------------------------------------------------------------
# Regions, events and boundary tensors
# ---------------------------------------------------------------------------------------------
#
# A *region* (or point) is a call inside an *owner* module: a child module, given as the module
# itself (``self.input_layernorm``, ``self.linear_fc2``), or a method of the owner, given as the
# bound method (``self._mlp_bda``, ``self._gated_norm_and_a2a``).

When = Literal["enter", "exit"]


@dataclass(frozen=True)
class Event:
    """Entering or leaving a region of the same owner.

    The tensor an event refers to is the first tensor of the region's first argument
    (``"enter"``) or of its output (``"exit"``).
    """

    region: Any  # a child module, or a method of the owner
    when: When


@dataclass(frozen=True)
class TensorRef:
    """A tensor seen at a region boundary, resolved when the action that uses it fires.

    Build with :meth:`input` (positional argument ``index``, after any offload group start was
    applied to it) or :meth:`output` (element ``index`` of the output tuple, or the output).
    """

    region: Any  # a child module, or a method of the owner
    side: Literal["input", "output"]
    index: int

    @classmethod
    def input(cls, region: Any, index: int = 0) -> TensorRef:
        """Positional argument ``index`` of ``region``."""
        return cls(region, "input", index)

    @classmethod
    def output(cls, region: Any, index: int = 0) -> TensorRef:
        """Output element ``index`` of ``region``."""
        return cls(region, "output", index)


def region_name(region: Any) -> str:
    """A readable name for a region (a module, or a method)."""
    if isinstance(region, torch.nn.Module):
        return type(region).__name__
    return getattr(region, "__name__", None) or getattr(region, "name", type(region).__name__)


class RegionCall:
    """One call of a region, as the strategies see it.

    Args:
        owner: The module that owns the region.
        name: The region name.
        state: The owner's per-forward state (event bus and captured tensors).
    """

    __slots__ = ("owner", "name", "state", "data")

    def __init__(self, owner: torch.nn.Module, name: Any, state):
        self.owner, self.name, self.state = owner, name, state
        # Per-call data of the strategies, keyed by strategy.
        self.data: dict = {}

    def on(self, event: Event, source: Hashable, action: Action) -> None:
        """Schedule ``action`` for ``event`` of the same owner.

        Scheduling again with the same ``source`` replaces the earlier action, so an action left
        over from a forward whose event never fired (an aborted micro-batch) never fires late.
        """
        self.state.defer(event, source, action)

    def capture(self, refs: Iterable[TensorRef]) -> None:
        """Record the tensors ``refs`` point at when they pass their region's boundary."""
        self.state.armed.update(refs)

    def uncapture(self, refs: Iterable[TensorRef]) -> None:
        """Stop recording ``refs`` and drop what was recorded for them."""
        for ref in refs:
            self.state.take_record(ref)

    def take(self, ref: TensorRef) -> Any:
        """The tensor recorded for ``ref`` (``None`` if it was not seen); stops recording it."""
        return self.state.take_record(ref)


class Action:
    """Something a strategy does at another region's boundary (see :meth:`RegionCall.on`)."""

    __slots__ = ()
    stage: ClassVar[int] = 0
    lifo: ClassVar[bool] = False

    def on_enter(self, hook_tensors: list) -> None:
        """Fire at a region's enter event; ``hook_tensors`` are taken from its first argument."""
        raise NotImplementedError(f"{type(self).__name__} cannot fire on an enter event.")

    def on_exit(self, value: Any, state) -> Any:
        """Fire at a region's exit event with its output; returns the (possibly new) output."""
        raise NotImplementedError(f"{type(self).__name__} cannot fire on an exit event.")


class Strategy:
    """What happens to one region's activations (see the module docstring).

    Subclasses set ``wraps = True`` if they run the region themselves (:meth:`run`); at most one
    such strategy is active per call, the first in :attr:`order`. Wrapping strategies with the
    same ``exclusive`` group cannot share a region. A strategy with ``replays = True`` replays
    the region with its block when active; the region's other strategies see that (``replayed``).
    A strategy with an ``owner`` attribute acts on that module's region (see
    ``runtime.install_activation_strategies``).

    Args:
        region: The region it acts on: a child module or a method of the owner.
    """

    __slots__ = ("region",)
    wraps: ClassVar[bool] = False
    replays: ClassVar[bool] = False
    order: ClassVar[int] = 10
    exclusive: ClassVar[Optional[str]] = None

    def __init__(self, region: Any):
        self.region = region

    def __repr__(self) -> str:
        return f"{type(self).__name__}({region_name(self.region)})"

    def expand(self) -> Iterable[Strategy]:
        """The strategies installed for this one (itself, or the hooks it creates)."""
        return (self,)

    def observes(self) -> Iterable[str]:
        """Other regions whose boundaries this strategy acts on (they must be observed)."""
        return ()

    def refs(self) -> Iterable[TensorRef]:
        """Boundary tensors this strategy may capture (see :meth:`RegionCall.capture`)."""
        return ()

    def active(self, owner: torch.nn.Module, replayed: bool) -> bool:
        """Whether the strategy applies to a call of ``owner``; ``replayed`` tells whether a
        replaying strategy of the region is active for the call.

        Called on every region call before anything is allocated for it, so it must be cheap.
        """
        return True

    def enter(self, call: RegionCall, args: tuple, kwargs: dict) -> tuple:
        """Before the region runs; returns its (possibly replaced) positional arguments."""
        return args

    def run(
        self, call: RegionCall, forward: Callable, recompute: Callable, args: tuple, kwargs: dict
    ) -> Any:
        """Run the region (wrapping strategies only). ``recompute`` reruns it in backward."""
        raise NotImplementedError

    def exit(self, call: RegionCall, out: Any) -> Any:
        """After the region returned ``out``; returns the (possibly replaced) output."""
        return out

    def abort(self, call: RegionCall) -> None:
        """The region raised after :meth:`enter`: undo what ``enter`` started."""


# ---------------------------------------------------------------------------------------------
# Recompute flavors (wrapping strategies)
# ---------------------------------------------------------------------------------------------


class _ForwardThenRecompute:
    """Call ``forward`` the first time and ``recompute`` on later calls.

    For a wrapped child module, the module's hooks already ran around the recorded forward, so
    the first call goes straight to the original ``forward``; a recompute re-enters through
    ``module.__call__`` so its hooks (for example parameter all-gathers) run again, exactly as
    when model code checkpointed the module itself.
    """

    __slots__ = ("forward", "recompute", "kwargs", "called")

    def __init__(self, forward: Callable, recompute: Callable, kwargs: Optional[dict] = None):
        self.forward, self.recompute, self.kwargs, self.called = forward, recompute, kwargs, False

    def __call__(self, *args, **kwargs):
        if self.kwargs:
            kwargs = {**self.kwargs, **kwargs}
        if not self.called:
            self.called = True
            return self.forward(*args, **kwargs)
        with runtime.recompute_guard():
            return self.recompute(*args, **kwargs)


class _Release(Action):
    """Release a recomputed output and hook its rebuild on the event's tensor."""

    __slots__ = ("ckpt",)
    stage = 1

    def __init__(self, ckpt):
        self.ckpt = ckpt

    def on_enter(self, hook_tensors: list) -> None:
        for tensor in hook_tensors:
            if tensor is not None:
                self.ckpt.discard_output_and_register_recompute(tensor)

    def on_exit(self, value: Any, state) -> Any:
        self.on_enter([runtime._first_tensor(value)])
        return value


class CheckpointWithoutOutputStrategy(Strategy):
    """Discard the region's output in forward and rebuild it in backward.

    Implemented with ``CheckpointWithoutOutput``.

    Args:
        region: The region.
        release_on: When the output storage is released; the rebuild hooks on the gradient of
            that event's tensor, which must be computed before the output is used in backward.
        retain_input_tensors: Keep outputs that share storage with an input when releasing.
        training_only: Only recompute while the owner is in training mode.
    """

    __slots__ = ("release_on", "retain_input_tensors", "training_only", "source")
    wraps = True
    order = 1
    exclusive = "execution"

    def __init__(
        self,
        region: Any,
        release_on: Event,
        *,
        retain_input_tensors: bool = False,
        training_only: bool = False,
    ):
        super().__init__(region)
        self.release_on = release_on
        self.retain_input_tensors = retain_input_tensors
        self.training_only = training_only
        self.source = (region, "recompute")

    def observes(self) -> Iterable[str]:
        return (self.release_on.region,)

    def active(self, owner, replayed) -> bool:
        return torch.is_grad_enabled() and (owner.training or not self.training_only)

    def run(self, call, forward, recompute, args, kwargs):
        ckpt = _checkpointing.CheckpointWithoutOutput(
            retain_input_tensors=self.retain_input_tensors
        )
        out = ckpt.checkpoint(_ForwardThenRecompute(forward, recompute, kwargs), *args)
        call.on(self.release_on, self.source, _Release(ckpt))
        return out


def _is_tensor_tuple(value: Any) -> bool:
    return (
        isinstance(value, (tuple, list))
        and any(torch.is_tensor(v) for v in value)
        and all(v is None or torch.is_tensor(v) for v in value)
    )


def _flatten_tensors(
    args: tuple, kwargs: dict, *, tensor_tuples: bool = False
) -> tuple[list, Callable[[tuple], tuple]]:
    """Split a call's tensors from its other arguments.

    Returns the tensors in order and ``rebuild(tensors) -> (args, kwargs)``. A reentrant
    checkpoint saves only positional tensors, so tensors must be passed to it positionally (to be
    detached for recompute) while everything else is captured. With ``tensor_tuples``, tuples and
    lists of tensors are split into their elements too.
    """
    names = list(kwargs)
    values = list(args) + [kwargs[name] for name in names]
    slots: list[tuple[int, Optional[int]]] = []  # (value index, index within a tuple value)
    tensors: list = []
    for i, value in enumerate(values):
        if torch.is_tensor(value):
            slots.append((i, None))
            tensors.append(value)
        elif tensor_tuples and _is_tensor_tuple(value):
            for j, item in enumerate(value):
                slots.append((i, j))
                tensors.append(item)
    nargs = len(args)

    def rebuild(flat: tuple) -> tuple:
        rebuilt = list(values)
        for (i, j), tensor in zip(slots, flat):
            if j is None:
                rebuilt[i] = tensor
            else:
                items = rebuilt[i] if isinstance(rebuilt[i], list) else list(rebuilt[i])
                items[j] = tensor
                rebuilt[i] = items
        for i in {i for i, j in slots if j is not None}:
            rebuilt[i] = type(values[i])(rebuilt[i])
        return tuple(rebuilt[:nargs]), dict(zip(names, rebuilt[nargs:]))

    return tensors, rebuild


def _tp_group(owner: torch.nn.Module):
    pg_collection = getattr(owner, "pg_collection", None)
    return pg_collection.tp if pg_collection is not None else getattr(owner, "tp_group", None)


class CheckpointStrategy(Strategy):
    """Recompute the whole region in backward, keeping its output.

    Args:
        region: The region.
        impl: ``"precision_aware"`` uses Transformer Engine's checkpoint under FP8/FP4 and the
            reentrant ``checkpointing.checkpoint`` otherwise; ``"tensor_parallel"`` always the
            latter; ``"non_reentrant"`` uses PyTorch's non-reentrant checkpoint, and only when
            grad is enabled and a tensor input requires grad.
        training_only: Only checkpoint while the owner is in training mode.
        distribute_saved_activations: Shard the saved first input across the TP group.
        delayed_fp8_context: Enter the delayed-scaling FP8 context around the checkpoint (TE
            samples it at checkpoint entry), for regions outside a block's FP8 context.
        preserve_rng_state: ``"non_reentrant"`` only: restore the RNG state for the recompute.
    """

    __slots__ = (
        "impl",
        "training_only",
        "distribute_saved_activations",
        "delayed_fp8_context",
        "preserve_rng_state",
    )
    wraps = True
    order = 1
    exclusive = "execution"

    def __init__(
        self,
        region: Any,
        *,
        impl: str = "precision_aware",
        training_only: bool = False,
        distribute_saved_activations: bool = False,
        delayed_fp8_context: bool = False,
        preserve_rng_state: bool = True,
    ):
        super().__init__(region)
        if impl not in ("precision_aware", "tensor_parallel", "non_reentrant"):
            raise ValueError(f"Unknown checkpoint implementation {impl!r}.")
        self.impl = impl
        self.training_only = training_only
        self.distribute_saved_activations = distribute_saved_activations
        self.delayed_fp8_context = delayed_fp8_context
        self.preserve_rng_state = preserve_rng_state

    def active(self, owner, replayed) -> bool:
        return owner.training or not self.training_only

    def run(self, call, forward, recompute, args, kwargs):
        return self.checkpoint(call.owner, forward, recompute, args, kwargs)

    def checkpoint(
        self,
        owner: torch.nn.Module,
        forward: Callable,
        recompute: Callable,
        args: tuple,
        kwargs: dict,
        *,
        tensor_tuples: bool = False,
    ) -> Any:
        """Run ``forward(*args, **kwargs)`` of ``owner`` under this checkpoint policy.

        ``recompute`` is called instead of ``forward`` when the checkpoint recomputes in
        backward. ``tensor_tuples`` also passes the elements of tensor tuples positionally (see
        ``_flatten_tensors``).
        """
        policy = self
        from megatron.core.enums import Fp8Recipe

        tensors, rebuild = _flatten_tensors(args, kwargs, tensor_tuples=tensor_tuples)
        call = _ForwardThenRecompute(forward, recompute)

        def flat_forward(*flat):
            flat_args, flat_kwargs = rebuild(flat)
            return call(*flat_args, **flat_kwargs)

        if policy.impl == "non_reentrant":
            if not (
                torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in tensors)
            ):
                return forward(*args, **kwargs)
            return torch.utils.checkpoint.checkpoint(
                flat_forward,
                *tensors,
                use_reentrant=False,
                preserve_rng_state=policy.preserve_rng_state,
            )

        distribute = policy.distribute_saved_activations
        if policy.impl == "tensor_parallel":
            return _checkpointing.checkpoint(flat_forward, distribute, *tensors)

        config = owner.config
        outer = nullcontext()
        if policy.delayed_fp8_context and config.fp8 and config.fp8_recipe == Fp8Recipe.delayed:
            from megatron.core.fp8_utils import get_fp8_context

            outer = get_fp8_context(config)
        with outer:
            return precision_aware_checkpoint(
                flat_forward,
                config,
                _tp_group(owner),
                *tensors,
                distribute_saved_activations=distribute,
            )


# ---------------------------------------------------------------------------------------------
# Installing
# ---------------------------------------------------------------------------------------------


def order_region(region: Any, strategies: Iterable[Strategy]) -> tuple[Strategy, ...]:
    """A region's strategies in the order the runtime applies them (see the module docstring).

    Raises if two strategies of the same ``exclusive`` group (or two replays) share the region.
    """
    strategies = list(strategies)
    seen: dict = {}
    for strategy in strategies:
        key = strategy.exclusive or ("replay" if strategy.replays else None)
        if key is None:
            continue
        if key in seen:
            raise ValueError(f"Region {region!r} cannot have both {seen[key]!r} and {strategy!r}.")
        seen[key] = strategy
    return tuple(sorted(strategies, key=lambda strategy: strategy.order))


def fire_exit_actions(actions: list[Action], value: Any, state) -> Any:
    """Fire exit actions by stage (see the module docstring); returns the final output."""
    if len(actions) > 1:
        stages = sorted({a.stage for a in actions})
        ordered: list[Action] = []
        for stage in stages:
            group = [a for a in actions if a.stage == stage]
            ordered.extend(reversed(group) if group[0].lifo else group)
        actions = ordered
    for action in actions:
        value = action.on_exit(value, state)
    return value


__all__ = [
    "Action",
    "CheckpointStrategy",
    "CheckpointWithoutOutputStrategy",
    "Event",
    "RegionCall",
    "Strategy",
    "TensorRef",
    "order_region",
]
