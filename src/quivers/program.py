"""Program: compile a morphism expression into a trainable nn.Module."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, cast

import torch
import torch.nn as nn
import torch.nn.functional as F

from quivers.continuous.morphisms import ContinuousMorphism
from quivers.core.morphisms import (
    ComposedMorphism,
    FiniteMorphism,
    FunctorMorphism,
    MarginalizedMorphism,
    Morphism,
    ProductMorphism,
    RepeatMorphism,
    _require_finite,
)
from quivers.qiec.entries import (
    EntryPoint,
    EntryRun,
    HostValue,
    entry_point,
    entry_points,
    invoke_entry,
)
from quivers.qiec.evaluator import RuntimeConstructor, RuntimeRecord
from quivers.qiec.execution import ExecutionDiagnostic, ExecutionFailure
from quivers.qiec.module import QiecModule
from quivers.qiec.numbers import NumberDomain
from quivers.structural.signature import Signature, Term
from quivers.structural.runtime import (
    host_arguments,
    host_result,
    structural_runtime_configuration,
)
from quivers.targets.artifact import Export, WasmArtifact

if TYPE_CHECKING:
    from quivers.stochastic.agenda import DeductionSystem


class Program(nn.Module):
    """Wraps a morphism expression as a trainable nn.Module.

    Traverses the morphism DAG, collects all learnable parameters
    and observed buffers, and provides a forward() that materializes
    the composed tensor.

    Supports finite tensor morphisms (which produce a
    membership tensor via ``forward()``) and ``ContinuousMorphism``
    instances (which expose ``rsample`` / ``log_prob``).

    Parameters
    ----------
    morphism : Morphism or ContinuousMorphism
        The root morphism expression (possibly a composition tree).

    Examples
    --------
    >>> from quivers import FinSet, morphism, Program
    >>> X = FinSet(name="X", cardinality=3)
    >>> Y = FinSet(name="Y", cardinality=4)
    >>> f = morphism(X, Y)
    >>> prog = Program(f)
    >>> out = prog()  # shape (3, 4)

    Attributes
    ----------
    deductions : dict[str, DeductionSystem]
        A compiled program's deductions by name, each run as a chart.
    """

    deductions: dict[str, DeductionSystem]

    def __init__(
        self,
        morphism: Morphism | ContinuousMorphism | nn.Module | None = None,
    ) -> None:
        super().__init__()
        # Parametric-program-template invokers, attached by the DSL
        # compiler when the module's export names a template rather
        # than a concrete morphism. Keyed by template name; each
        # invoker instantiates the template at concrete arguments
        # and returns the resulting Program.
        self.templates: dict[str, Callable[..., Program]] = {}
        self._chart_item_readers: dict[
            str, Callable[[QiecModule, tuple[object, ...]], RuntimeConstructor]
        ] = {}
        #: The checked projection of the compiled module, or ``None``
        #: for a Program built directly around a morphism.
        self.qiec: QiecModule | None = None
        #: The module's syntax signatures by name, attached by the DSL
        #: compiler; empty for a Program built directly around a morphism.
        self.syntaxes: dict[str, Signature] = {}
        if isinstance(morphism, Morphism):
            _require_finite(morphism)
        self._morphism = morphism
        self._is_continuous = isinstance(morphism, ContinuousMorphism)
        self._is_callable_module = (
            isinstance(morphism, nn.Module)
            and not isinstance(morphism, ContinuousMorphism)
            and not isinstance(morphism, Morphism)
        )

        # registering the module tree makes all parameters visible
        # to optimizer via self.parameters()
        if morphism is None:
            # A morphism-less Program is a container for structural
            # artifacts (signatures, encoders, decoders, losses)
            # in a module that declares no top-level exported morphism.
            self._root = None
        elif self._is_continuous or self._is_callable_module:
            # continuous morphisms and parser modules are already nn.Modules
            self._root = morphism
        else:
            self._root = cast(Morphism, morphism).module()

    def chart_item(
        self, deduction: str, item: tuple[object, ...]
    ) -> RuntimeConstructor:
        """Read a chart item as a value of a deduction's Item family.

        Pass the result to a computation that takes the deduction's Item,
        such as a computation that quotes the item and normalizes its
        meaning. A bound occurrence is read at its depth in the item.

        Parameters
        ----------
        deduction : str
            The name of the deduction that produced the chart.
        item : tuple[object, ...]
            A chart item, such as one of the chart's goal items.

        Returns
        -------
        RuntimeConstructor
            A checked-family value to pass to `run`.

        Raises
        ------
        ExecutionFailure
            If the program has no checked module.
        KeyError
            If no deduction of this name has a chart in the program.
        ValueError
            If the deduction has no checked Item family or the item does
            not spell one of its values.
        """
        read = self._chart_item_readers[deduction]
        return read(self._checked_module(), item)

    def _checked_module(self) -> QiecModule:
        """The checked module the Program's entry points live in.

        Returns
        -------
        QiecModule
            The module.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-module`` if the Program has none.
        """
        if self.qiec is None:
            raise ExecutionFailure(
                ExecutionDiagnostic(
                    code="qiec-run-module",
                    message="this Program was not compiled from source and has no "
                    "checked module to run entry points in",
                    computation="",
                )
            )
        return self.qiec

    def entry_points(self) -> tuple[EntryPoint, ...]:
        """The executable entry points of the compiled module.

        Returns
        -------
        tuple[EntryPoint, ...]
            Every ``program`` and ``define`` computation, in declaration
            order, as [`entry_points`][quivers.qiec.entries.entry_points]
            lists them.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-module`` if the Program has no checked
            module.
        """
        return entry_points(self._checked_module())

    def entry(self, name: str) -> EntryPoint:
        """One entry point of the compiled module, by name.

        Parameters
        ----------
        name : str
            The entry's source name.

        Returns
        -------
        EntryPoint
            The entry.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-module`` if the Program has no checked
            module, or ``qiec-run-computation`` for an unknown name.
        """
        return entry_point(self._checked_module(), name)

    def compile_wasm(
        self,
        exports: str | Export | Sequence[str | Export],
        *,
        max_memory: int = 256 * 1024 * 1024,
    ) -> WasmArtifact:
        """Compile computations and program drivers into one WebAssembly module.

        Parameters
        ----------
        exports
            Entry names or quivers.targets.wasm.Export specializations.
        max_memory
            Limit on linear memory in bytes.

        Returns
        -------
        WasmArtifact
            Validated binary, layout, browser loader and TypeScript interface.

        Raises
        ------
        ValueError
            An entry needs an operation unavailable in the Wasm runtime.
        ExecutionFailure
            There is no checked program or a specialization is invalid.
        ImportError
            The optional wasm dependency is missing.
        """
        from quivers.targets.wasm import compile_wasm

        return compile_wasm(self._checked_module(), exports, max_memory=max_memory)

    def compile_tensor(
        self, name: str, *, static_arguments: Sequence[str] = ()
    ) -> Callable[..., torch.Tensor | RuntimeRecord]:
        """Compile a pure tensor computation for repeated PyTorch calls.

        Parameters
        ----------
        name
            Name of a checked computation with static tensor shapes.
        static_arguments
            Complete specialization of the static telescope as NAME=TERM
            assignments. A monomorphic entry needs no assignments.

        Returns
        -------
        Callable[..., torch.Tensor | RuntimeRecord]
            A positional tensor function in declaration order. The caller
            provides tensors of the specialized shapes and kinds. All Real
            tensors must use one floating dtype on one device. The function
            returns a tensor or closed RuntimeRecord with native autograd.
            Record computations can also take RuntimeRecord arguments and
            Python integer and Boolean metadata. Use finite
            inputs and finite intermediate scores. Fused operations may
            round differently from the reference machine.

        Raises
        ------
        ValueError
            If the computation cannot be compiled as dense tensor operations.
        ExecutionFailure
            If the program has no checked module or specialization fails.
        """
        from quivers.qiec._tensor_compile import compile_tensor

        return compile_tensor(self._checked_module(), name, tuple(static_arguments))

    def run(
        self,
        name: str,
        *arguments: HostValue | Term,
        data: Mapping[str, HostValue] | None = None,
        sites: Mapping[str, HostValue] | None = None,
        static_arguments: Sequence[str] = (),
        fuel: int | None = None,
        seed: int | None = None,
        numbers: NumberDomain | None = None,
    ) -> EntryRun:
        """Invoke an entry point on the reference machine.

        The invocation is the one ``qvr run`` and the REPL's ``:run``
        make, through [`invoke_entry`][quivers.qiec.entries.invoke_entry],
        with the same validation, providers, trace, and error codes. A
        value of a signature's sort family is a structural
        [`Term`][quivers.structural.Term] on this side: a term given for a
        family parameter is converted to the family's value, and a family
        value returned is converted back to a term.

        Parameters
        ----------
        name : str
            The entry's source name.
        *arguments : HostValue or Term
            Host values for its value parameters, in order; a structural
            term stands for a value of its sort's family.
        data : Mapping[str, HostValue] | None
            A program's parameters by name.
        sites : Mapping[str, HostValue] | None
            The sites a program run conditions on; every other site is
            drawn. A stacked site's value has one leading axis per
            enclosing loop. A key ``"<label>@<n>"`` conditions on one
            visit to a site, with visits counted from zero.
        static_arguments : Sequence[str]
            ``NAME=TERM`` specializations of a computation's telescope.
        fuel : int | None
            A step budget for the run.
        seed : int | None
            A seed for the reference generator the run draws with.
        numbers : NumberDomain | None
            Numeric domain of a computation. The default uses float64 on
            the CPU with source arithmetic. With ``NumberDomain(fused=True)``,
            eligible pure regions may use fused PyTorch kernels. A change
            in rounding may change subsequent decisions.

        Returns
        -------
        EntryRun
            The value, a program's log joint, and the execution result.

        Raises
        ------
        ExecutionFailure
            With code ``qiec-run-module`` if the Program has no checked
            module, and otherwise as
            [`invoke_entry`][quivers.qiec.entries.invoke_entry] raises.
        """
        module = self._checked_module()
        run = invoke_entry(
            module,
            name,
            host_arguments(module, self, name, arguments),
            data=data,
            sites=sites,
            static_arguments=static_arguments,
            runtime=structural_runtime_configuration(module, self, name),
            fuel=fuel,
            seed=seed,
            numbers=numbers,
        )
        value = host_result(module, self, run.value)
        return run if value is run.value else run.with_(value=value)

    @property
    def morphism(self) -> Morphism | ContinuousMorphism | nn.Module | None:
        """The underlying morphism expression, or ``None`` for a
        morphism-less module (one declaring only signatures /
        encoders / decoders / losses, or exporting a parametric
        program template that has not been instantiated)."""
        return self._morphism

    def _missing_morphism_error(self, attribute: str) -> TypeError:
        """Build the error for ``domain`` / ``codomain`` access on a
        Program that wraps no morphism.

        A ``TypeError`` (rather than ``AttributeError``) is required
        here: a property that raises ``AttributeError`` is re-routed
        through ``nn.Module.__getattr__``, which replaces the message
        with a generic missing-attribute one.
        """
        if self.templates:
            names = sorted(self.templates)
            listed = ", ".join(repr(n) for n in names)
            noun = "templates" if len(names) > 1 else "template"
            return TypeError(
                f"this Program has no {attribute}: it exports the "
                f"parametric program {noun} {listed}, which denotes a "
                f"parameter-indexed family of kernels rather than a "
                f"single morphism. Instantiate the template at concrete "
                f"arguments (e.g. ``program.{names[0]}(...)``) and read "
                f".{attribute} on the returned Program."
            )
        return TypeError(
            f"this Program has no exported morphism, so its {attribute} "
            f"is undefined; the module declares structural artifacts "
            f"(signatures, encoders, decoders, losses) only"
        )

    @property
    def domain(self):
        """Domain of the underlying morphism.

        Raises
        ------
        TypeError
            If the Program wraps no morphism (an uninstantiated
            parametric template or a structural-artifact container).
        """
        if self._morphism is None:
            raise self._missing_morphism_error("domain")
        return self._morphism.domain

    @property
    def codomain(self):
        """Codomain of the underlying morphism.

        Raises
        ------
        TypeError
            If the Program wraps no morphism (an uninstantiated
            parametric template or a structural-artifact container).
        """
        if self._morphism is None:
            raise self._missing_morphism_error("codomain")
        return self._morphism.codomain

    def rsample(
        self,
        x: torch.Tensor,
        sample_shape: torch.Size = torch.Size(),
    ) -> torch.Tensor:
        """Reparameterized sample (continuous programs only).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        sample_shape : torch.Size
            Extra leading sample dimensions.

        Returns
        -------
        torch.Tensor
            Sampled output.

        Raises
        ------
        TypeError
            If the underlying morphism is not continuous.
        """
        if not isinstance(self._morphism, ContinuousMorphism):
            raise TypeError("rsample is only available for continuous programs")

        return cast(torch.Tensor, self._morphism.rsample(x, sample_shape))

    def log_prob(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """Log-probability (continuous programs only).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.
        y : torch.Tensor
            Output tensor.

        Returns
        -------
        torch.Tensor
            Log-probability of y given x.

        Raises
        ------
        TypeError
            If the underlying morphism is not continuous.
        """
        if not isinstance(self._morphism, ContinuousMorphism):
            raise TypeError("log_prob is only available for continuous programs")

        return cast(torch.Tensor, self._morphism.log_prob(x, y))

    def forward(self, n_steps: int | None = None) -> torch.Tensor:
        """Materialize the composed tensor (discrete programs only).

        Parameters
        ----------
        n_steps : int or None
            If provided, sets the step count on all
            ``RepeatMorphism`` instances in the morphism tree
            before materializing. This allows runtime-variable
            sequence lengths for models using ``repeat(f)``.

        Returns
        -------
        torch.Tensor
            Tensor of shape ``(*domain.shape, *codomain.shape)`` with
            values in [0, 1].

        Raises
        ------
        TypeError
            If the underlying morphism is continuous.
        """
        if self._morphism is None:
            raise TypeError(
                "forward() is not supported on a Program with no exported "
                "morphism; this module declares structural artifacts only"
            )
        if self._is_continuous:
            raise TypeError(
                "forward() is not supported for continuous programs; "
                "use rsample() or log_prob() instead"
            )

        if n_steps is not None:
            self._set_repeat_steps(n_steps)

        return cast(FiniteMorphism, self._morphism).tensor

    def _set_repeat_steps(self, n: int) -> None:
        """Set n_steps on all RepeatMorphism nodes in the tree.

        Parameters
        ----------
        n : int
            Number of repetition steps.
        """

        def _walk(m: Morphism) -> None:
            if isinstance(m, RepeatMorphism):
                m.n_steps = n

            # traverse composition tree
            if isinstance(m, (ComposedMorphism, ProductMorphism)):
                _walk(m._left)
                _walk(m._right)

            if isinstance(m, (MarginalizedMorphism, FunctorMorphism, RepeatMorphism)):
                _walk(m._inner)

        if isinstance(self._morphism, Morphism):
            _walk(self._morphism)

    def log_membership(self) -> torch.Tensor:
        """Log of the membership tensor.

        Returns
        -------
        torch.Tensor
            Log-membership values.  Entries near 0 map to large
            negative values.
        """
        t = cast(FiniteMorphism, self._morphism).tensor
        return torch.log(t.clamp(min=1e-7))

    def nll_loss(
        self,
        domain_indices: torch.Tensor,
        codomain_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Negative log-likelihood loss for observed (domain, codomain) pairs.

        For each pair (x, y), computes -log(tensor[x, y]).
        Suitable when the morphism represents fuzzy membership and
        observed pairs should have high membership.

        Parameters
        ----------
        domain_indices : torch.Tensor
            Integer tensor of shape (batch,) or (batch, n_domain_dims)
            indexing into the domain.
        codomain_indices : torch.Tensor
            Integer tensor of shape (batch,) or (batch, n_codomain_dims)
            indexing into the codomain.

        Returns
        -------
        torch.Tensor
            Scalar mean negative log-likelihood.
        """
        t = cast(FiniteMorphism, self._morphism).tensor

        # handle both flat and multi-dimensional indexing
        if domain_indices.ndim == 1:
            domain_indices = domain_indices.unsqueeze(-1)

        if codomain_indices.ndim == 1:
            codomain_indices = codomain_indices.unsqueeze(-1)

        # combine indices
        indices = torch.cat([domain_indices, codomain_indices], dim=-1)

        # index into the tensor
        idx_tuple = tuple(indices[:, i] for i in range(indices.shape[1]))
        values = t[idx_tuple]

        return -torch.log(values.clamp(min=1e-7)).mean()

    def bce_loss(self, target: torch.Tensor) -> torch.Tensor:
        """Binary cross-entropy between the morphism tensor and a target.

        Parameters
        ----------
        target : torch.Tensor
            Target tensor of the same shape as the morphism tensor,
            with values in [0, 1].

        Returns
        -------
        torch.Tensor
            Scalar BCE loss.
        """
        t = cast(FiniteMorphism, self._morphism).tensor
        return F.binary_cross_entropy(t, target)


__all__ = ["Program"]
