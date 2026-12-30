"""Run host-backed structural computations on the reference machine."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from functools import cached_property
from types import MappingProxyType
from typing import cast
from weakref import WeakKeyDictionary

import didactic.api as dx
import torch

from quivers._instances import InstanceTable
from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE, ValueModel
from quivers.qiec._models import QiecModel
from quivers.qiec.builtins import compute_handler
from quivers.qiec.canonical import (
    LOG_WEIGHT,
    sampleable_type,
    sampled_element,
    tensor_shape,
)
from quivers.qiec.deduction_outcomes import validate_outcome_key
from quivers.qiec.effects import EffectRef, HandlerDef
from quivers.qiec.evaluator import (
    ClauseContext,
    RuntimeAttachments,
    RuntimeConstructor,
    RuntimeHandler,
)
from quivers.qiec.execution import (
    ExecutionResult,
    RuntimeConfiguration,
    RuntimeValidator,
    run_named,
)
from quivers.qiec.identifiers import TypeId
from quivers.qiec.module import NamedEffectInstance, QiecModule
from quivers.qiec.numbers import host_index
from quivers.qiec.program_runtime import computation_runtime
from quivers.qiec.names import member_name
from quivers.qiec.structured_sampleables import FiniteSampleable
from quivers.qiec.types import REAL, TypeApplication, TypeExpr
from quivers.structural import Decoder, Encoder, Signature, Term, TermArg
from quivers.structural.losses import LossRegistry
from quivers.structural.families import (
    SignatureFamilies,
    SignatureFamilyError,
    signature_families,
)


type _DecoderLayout = tuple[
    Signature, int, tuple[tuple[str, tuple[tuple[type, TermArg], ...]], ...]
]


def _decoder_layout(decoder: Decoder) -> _DecoderLayout:
    """Snapshot the declarations that determine the decoder's support.

    Parameters
    ----------
    decoder
        The decoder, whose learnable tensors are deliberately omitted.

    Returns
    -------
    tuple
        The signature, depth and finite vocabularies in stable order.
    """
    vocabularies = tuple(
        (sort, tuple((type(value), value) for value in vocabulary))
        for sort, vocabulary in sorted(decoder.data_vocab.items())
    )
    return decoder.signature, decoder.depth, vocabularies


class PreparedDecoderSupport(ValueModel):
    """Static candidates, kept independently of a live neural decoder.

    Parameters
    ----------
    sort
        The structural sort.
    max_candidates
        The bound used to prepare this support.
    families
        The signature's families, whose root family the points inhabit.
    candidates
        Pairs of typed run-time values and their source structural terms.
    layout
        The support-defining decoder declarations.
    """

    sort: str
    max_candidates: int
    families: SignatureFamilies = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    candidates: tuple = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    layout: tuple = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    @property
    def element(self) -> TypeApplication:
        """The type of a point.

        Returns
        -------
        TypeApplication
            The family of the support's sort.
        """
        return self.families.type_of(self.sort)

    def distribution(self, decoder: Decoder, code: torch.Tensor) -> FiniteSampleable:
        """Score this support with the decoder at the current invocation.

        Parameters
        ----------
        decoder, code
            The same structural decoder configuration and a floating code of
            the declared width, with any live parameters.

        Returns
        -------
        FiniteSampleable
            The fixed typed points with fresh differentiable log weights.

        Raises
        ------
        ValueError
            If the code or decoder configuration does not match the support.
        """
        width = decoder.sort_dims.get(self.sort)
        if width is None:
            raise ValueError(
                f"the decoder has no embedding width for sort {self.sort!r}"
            )
        if (
            not isinstance(code, torch.Tensor)
            or code.shape != (width,)
            or not code.is_floating_point()
        ):
            raise ValueError(
                f"decoder support expects one code of shape ({width},) with floating dtype"
            )
        if _decoder_layout(decoder) != self.layout:
            raise ValueError(
                "the finite decoder support's signature, depth or vocabulary changed"
            )
        values, terms = zip(*self.candidates, strict=True)
        masses = torch.stack(
            [decoder.log_prob(term, code, sort=self.sort) for term in terms]
        )
        return FiniteSampleable(
            element=self.element,
            values=values,
            log_weights=masses,
            registry=self.families.registry,
        )


class FiniteDecoderSupport(QiecModel):
    """A decoder restricted to an explicit finite set of closed terms.

    The candidates are values of the signature's sort family in a module
    (see `quivers.structural.families`), so a draw from the law is an
    ordinary family value that computations analyze by cases. Repeated
    identical candidates name the same term. Only first-order term
    signatures are supported, since a closed candidate of a binding
    signature would need variables in its scopes.

    Parameters
    ----------
    decoder
        The decoder whose log probability determines the conditional law.
    sort
        The object sort of the candidates.
    candidates
        The supplied finite support. Every term must be in the decoder's
        domain, including its depth and data-vocabulary restrictions.
    max_candidates
        A positive bound on the number of supplied entries, checked before
        validating terms. Exceeding the bound refuses the entire support.
    module
        The module whose families the candidates are values of; the
        signature's own name when empty.
    """

    decoder: Decoder = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    sort: str
    candidates: tuple[Term, ...] = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    max_candidates: int
    module: str = ""

    @dx.model_validator()
    def _validate_support(self) -> None:
        """Ensure the candidate set fits the bound and the checked carrier.

        Raises
        ------
        ValueError
            If the set is empty, the bound does not admit all entries, the
            signature binds variables, or the sort is not an object sort.
        """
        if type(self.max_candidates) is not int or self.max_candidates < 1:
            raise ValueError(
                "a finite decoder support needs a positive candidate bound"
            )
        if not self.candidates or len(self.candidates) > self.max_candidates:
            raise ValueError(
                f"decoder support must have from 1 to {self.max_candidates} candidate entries"
            )
        if not self.decoder.signature.is_first_order():
            raise ValueError("finite decoder support requires a first-order signature")
        _ = self._prepared

    @cached_property
    def families(self) -> SignatureFamilies:
        """The families the candidates are values of.

        Returns
        -------
        SignatureFamilies
            The signature's families in the support's module.
        """
        signature = self.decoder.signature
        return signature_families(signature, self.module or signature.name)

    @cached_property
    def _prepared(self) -> PreparedDecoderSupport:
        """The checked support, code-independent and reusable between fits.

        Returns
        -------
        PreparedDecoderSupport
            Typed points and their static declaration, holding no live decoder.
        """
        return PreparedDecoderSupport(
            sort=self.sort,
            max_candidates=self.max_candidates,
            families=self.families,
            candidates=self._checked_candidates,
            layout=_decoder_layout(self.decoder),
        )

    @classmethod
    def complete(
        cls,
        decoder: Decoder,
        *,
        sort: str,
        max_candidates: int,
        module: str = "",
    ) -> FiniteDecoderSupport:
        """Prepare the complete support of a productive depth-bounded decoder.

        Parameters
        ----------
        decoder
            The first-order decoder and its depth bound.
        sort
            The root object sort to expand.
        max_candidates
            The most terms to materialize. It must be positive.
        module
            The module whose families the candidates are values of.

        Returns
        -------
        FiniteDecoderSupport
            Every term admitted by the given structural decoder at this root.
            When its local distributions are valid, its normalized law
            agrees with the original decoder.

        Raises
        ------
        ValueError
            If a reachable branch is unproductive, the domain is unsupported,
            or the number of terms exceeds the bound.
        """
        if not decoder.signature.is_first_order():
            raise ValueError("finite decoder support requires a first-order signature")
        return cls(
            decoder=decoder,
            candidates=decoder.complete_support(sort, max_candidates),
            sort=sort,
            max_candidates=max_candidates,
            module=module,
        )

    @property
    def element(self) -> TypeApplication:
        """The nominal QIEC type of a point of this support.

        Returns
        -------
        TypeApplication
            The family of the selected structural sort.
        """
        return self.families.type_of(self.sort)

    @cached_property
    def _checked_candidates(self) -> tuple[tuple[RuntimeConstructor, Term], ...]:
        """Check and retain each distinct term with its typed representation.

        Returns
        -------
        tuple
            Constructor and structural term pairs in first appearance order.

        Raises
        ------
        ValueError
            If a candidate is not a closed term of the support's sort.
        """
        validate_outcome_key(self.element, self.families.registry)
        candidates: dict[RuntimeConstructor, Term] = {}
        for term in self.candidates:
            try:
                value = self.families.value(term, self.sort)
            except SignatureFamilyError as error:
                raise ValueError(
                    f"a decoder candidate does not inhabit sort {self.sort!r}: {error}"
                ) from error
            candidates.setdefault(value, term)
        return tuple(candidates.items())

    def distribution(self, code: torch.Tensor) -> FiniteSampleable:
        """Build the conditional decoder law at one unbatched code.

        Parameters
        ----------
        code
            One embedding of the selected object sort.

        Returns
        -------
        FiniteSampleable
            The same supplied terms with freshly evaluated log masses,
            normalized over this set by the finite sampleable.

        Raises
        ------
        ValueError
            If the code has the wrong shape or the decoder's signature,
            depth or vocabularies have changed.
        RuntimeError
            If a supplied term violates the decoder's depth or vocabulary
            restriction, or the decoder lacks a required component.
        DistributionError
            If the finite law has no positive mass or invalid log masses.
        """
        return self._prepared.distribution(self.decoder, code)


_PREPARED: WeakKeyDictionary[Decoder, dict[str, PreparedDecoderSupport]] = (
    WeakKeyDictionary()
)
"""Each decoder's prepared complete support, by module, built once."""


def prepared_support(decoder: Decoder, module: str) -> PreparedDecoderSupport:
    """A bounded decoder's complete support as values of a module's families.

    Parameters
    ----------
    decoder
        A decoder whose declaration bounds its support; compilation records
        the bound and the checked candidate terms on it.
    module
        The module whose families the points are values of.

    Returns
    -------
    PreparedDecoderSupport
        The support, prepared once per decoder and module.

    Raises
    ------
    TypeError
        If the decoder declares no bounded support.
    """
    terms = decoder.support_terms
    limit = decoder.support_limit
    if terms is None or limit is None:
        raise TypeError(f"decoder {decoder.name!r} declares no bounded support")
    by_module = _PREPARED.setdefault(decoder, {})
    known = by_module.get(module)
    if known is None:
        known = FiniteDecoderSupport(
            decoder=decoder,
            sort=decoder._resolve_sort(None),
            candidates=terms,
            max_candidates=limit,
            module=module,
        )._prepared
        by_module[module] = known
    return known


def _tensor_value(type_: TypeExpr, value: object) -> bool:
    """Return whether a torch tensor has the checked tensor shape.

    Parameters
    ----------
    type_
        The closed QIEC type whose tensor shape supplies the expected rank
        and any literal dimensions.
    value
        The host value to validate.

    Returns
    -------
    bool
        Whether ``value`` is a tensor matching every statically known
        dimension of ``type_``.
    """

    shape = tensor_shape(type_)
    if shape is None or not isinstance(value, torch.Tensor):
        return False
    dimensions = shape[1]
    if value.ndim != len(dimensions):
        return False
    for actual, expected in zip(value.shape, dimensions, strict=True):
        literal = getattr(expected, "value", None)
        if isinstance(literal, int) and actual != literal:
            return False
    return True


class StructuralRuntimeProvider(QiecModel):
    """PyTorch components and validators for one structural invocation.

    Parameters
    ----------
    runtimes
        The host handlers implementing the module's structural computations.
    term_types
        Type identities of signature sort families, with their families
        and sorts; a value of one is a runtime constructor of the family.
    graph_types
        Type identities of graph families, whose host values are
        structural :class:`Term` instances.
    name
        The provider name recorded in execution results and traces.
    """

    runtimes: tuple[RuntimeHandler, ...] = dx.field(
        opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    term_types: Mapping[TypeId, tuple[SignatureFamilies, str]] = dx.field(
        default=MappingProxyType({}), opaque=True, extras=OPAQUE_BY_VALUE
    )
    graph_types: frozenset[TypeId] = dx.field(
        default=frozenset(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    name: str = "structural"

    def attach(self, module: QiecModule, attachments: RuntimeAttachments) -> None:
        """Attach each host computation handler.

        Parameters
        ----------
        module
            The checked module, unused because the handlers were selected
            while constructing this provider.
        attachments
            The invocation's attachment table.
        """

        del module
        for runtime in self.runtimes:
            attachments.bind_handler(runtime)

    def validator_for(self, type_: TypeExpr) -> RuntimeValidator | None:
        """Return the validator for structural values and torch values.

        Parameters
        ----------
        type_
            The closed QIEC type a host argument or result must inhabit.

        Returns
        -------
        RuntimeValidator | None
            A predicate for scalar weights, family values, graphs, tensors,
            and structural products, or ``None`` when the provider does not
            cover ``type_``.
        """

        if type_ == REAL or type_ == LOG_WEIGHT:
            return lambda value: (
                isinstance(value, int | float)
                and not isinstance(value, bool)
                or isinstance(value, torch.Tensor)
                and value.shape == ()
            )
        if (
            isinstance(type_, TypeApplication)
            and type_.constructor.id in self.term_types
        ):
            return lambda value: (
                isinstance(value, RuntimeConstructor) and value.result_type == type_
            )
        if (
            isinstance(type_, TypeApplication)
            and type_.constructor.id in self.graph_types
        ):
            return lambda value: isinstance(value, Term)
        if tensor_shape(type_) is not None:
            return lambda value: _tensor_value(type_, value)
        if isinstance(type_, TypeApplication) and type_.constructor.name.startswith(
            "Product"
        ):
            components = tuple(
                item for item in type_.arguments if isinstance(item, TypeApplication)
            )
            validators = tuple(self.validator_for(item) for item in components)
            if len(validators) != len(type_.arguments) or any(
                validator is None for validator in validators
            ):
                return None

            def product(value: object) -> bool:
                """Check a structural product componentwise.

                Parameters
                ----------
                value
                    The host value to validate against the product type.

                Returns
                -------
                bool
                    Whether ``value`` is a tuple whose components pass the
                    corresponding validators.
                """

                return (
                    isinstance(value, tuple)
                    and len(value) == len(validators)
                    and all(
                        validator is not None and validator(item)
                        for validator, item in zip(validators, value, strict=True)
                    )
                )

            return product
        return None


def module_families(
    module: QiecModule, program: quivers.program.Program
) -> dict[TypeId, tuple[SignatureFamilies, str]]:
    """The sort families of a compiled program's term signatures in a module.

    Parameters
    ----------
    module
        The checked module.
    program
        The compiled program, which holds the runtime signatures.

    Returns
    -------
    dict
        Each family's type identity with its families and sort.
    """
    found: dict[TypeId, tuple[SignatureFamilies, str]] = {}
    declared = {family.type_constructor.id for family in module.families}
    for signature in getattr(program, "syntaxes", {}).values():
        if not isinstance(signature, Signature) or signature.is_graph():
            continue
        families = signature_families(signature, module.module)
        for sort, family in families.families.items():
            identity = family.type_constructor.id
            if identity in declared:
                found[identity] = (families, sort)
    return found


def _graph_types(
    module: QiecModule, program: quivers.program.Program
) -> frozenset[TypeId]:
    """The opaque families of a compiled program's graph signatures.

    Parameters
    ----------
    module
        The checked module.
    program
        The compiled program.

    Returns
    -------
    frozenset of TypeId
        Their type identities.
    """
    names = {
        member_name(name, "Graph")
        for name, signature in getattr(program, "syntaxes", {}).items()
        if isinstance(signature, Signature) and signature.is_graph()
    }
    return frozenset(
        family.type_constructor.id for family in module.families if family.name in names
    )


def _validator_for(
    type_: TypeExpr,
    provider: StructuralRuntimeProvider,
    *,
    decoder_law: bool = False,
) -> RuntimeValidator | None:
    """Return the structural validator for one closed runtime type.

    Parameters
    ----------
    type_
        The closed QIEC type to validate at the host boundary.
    provider
        A provider that knows the module's structural types.
    decoder_law
        Whether the requested operation returns a checked finite decoder law.

    Returns
    -------
    RuntimeValidator | None
        The matching predicate, or ``None`` when the structural provider does
        not cover ``type_``.
    """

    if decoder_law:
        element = sampled_element(type_)
        if element is not None:
            return lambda value: (
                isinstance(value, FiniteSampleable) and value.element == element
            )
    return provider.validator_for(type_)


def structural_handler_definition(
    effect: EffectRef,
    result: TypeExpr,
    *,
    instance_name: str,
    computation_name: str,
) -> HandlerDef:
    """Build the stable checked handler signature for one neural attachment.

    Parameters
    ----------
    effect
        The applied ``Compute`` interface served by the attachment.
    result
        The closed result type returned by the host component.
    instance_name
        The source-derived effect-instance name.
    computation_name
        The source-derived structural computation name.

    Returns
    -------
    HandlerDef
        A stable foreign handler declaration for the component.
    """

    runtime = compute_handler(
        lambda argument, _context: argument,
        effect=effect,
        result_validator=lambda _value: True,
        answer_type=result,
        key=f"structural-{instance_name}-{computation_name}",
    )
    return runtime.definition.with_(
        name=f"__structural_{instance_name}_{computation_name}",
    )


def _as_term(value: object, families: SignatureFamilies | None) -> Term:
    """The structural term a family value stands for at the host boundary.

    Parameters
    ----------
    value
        A runtime value: a family constructor, or a graph term.
    families
        The families of the component's signature, ``None`` for a graph.

    Returns
    -------
    Term
        The structural term.

    Raises
    ------
    TypeError
        If the value is neither a family value nor a term.
    """
    if families is not None and isinstance(value, RuntimeConstructor):
        return families.term(value)
    if isinstance(value, Term):
        return value
    raise TypeError(f"a structural component received {type(value).__name__}")


def _loss_value(
    program: quivers.program.Program, name: str, argument: object
) -> torch.Tensor:
    """Evaluate one named loss entry under its term argument.

    Parameters
    ----------
    program
        The compiled program containing the structural loss registry.
    name
        The loss entry to evaluate.
    argument
        The structural term supplied to the loss body and optional weight.

    Returns
    -------
    torch.Tensor
        The weighted loss value, retaining its autograd graph.
    """

    registry = cast(LossRegistry, program.losses)
    entry = next(item for item in registry.entries if item.name == name)
    environment = {"term": argument}
    value = entry.body(environment)
    if not isinstance(value, torch.Tensor):
        value = torch.tensor(float(value))
    if entry.weight is None:
        return value
    weight = entry.weight(environment)
    if not isinstance(weight, torch.Tensor):
        weight = torch.tensor(float(weight))
    return value * weight


def _component_function(
    program: quivers.program.Program,
    module: QiecModule,
    instance: NamedEffectInstance,
) -> Callable[[object, ClauseContext], object]:
    """Resolve one structural instance to its compiled PyTorch operation.

    Values of a signature's sort families cross into the component as
    structural terms and come back as family values, through the codec of
    `quivers.structural.families`.

    Parameters
    ----------
    program
        The compiled container supplying encoder, decoder, and loss objects.
    module
        The checked module, whose name the families' identities derive from.
    instance
        The QIEC effect instance whose source provenance names the component.

    Returns
    -------
    Callable[[object, ClauseContext], object]
        The host operation installed as the instance's ``Compute.run``
        clause.

    Raises
    ------
    KeyError
        If the structural registry has no component named by ``instance``.
    ValueError
        If the instance lacks structural provenance or names an unknown role.
    """

    path = instance.origin.structural_path
    if len(path) < 5 or path[0] != "structural":
        raise ValueError(f"instance {instance.name!r} is not structural")
    role = str(path[1])
    name = str(path[2])
    owner = str(path[4])

    def families_of(signature: Signature) -> SignatureFamilies | None:
        """The families of a component's signature, ``None`` for a graph.

        Parameters
        ----------
        signature
            The signature.

        Returns
        -------
        SignatureFamilies or None
            Its families in this module.
        """
        if signature.is_graph():
            return None
        return signature_families(signature, module.module)

    if role == "encoder":
        encoders = cast(Mapping[str, Encoder], program.encoders)
        encoder = encoders[owner]
        families = families_of(encoder.signature)
        return lambda argument, _context: encoder(_as_term(argument, families))
    if role == "decoder":
        decoder = cast(Mapping[str, Decoder], program.decoders)[owner]
        families = families_of(decoder.signature)
        root = decoder._resolve_sort(None)

        def decode(argument: object, _context: ClauseContext) -> object:
            """Sample a term and return it as a family value.

            Parameters
            ----------
            argument
                The code.
            _context
                The enclosing clause context, unused.

            Returns
            -------
            object
                The decoded value.

            Raises
            ------
            TypeError
                If the code is not a tensor.
            """
            if not isinstance(argument, torch.Tensor):
                raise TypeError(f"decoder {owner!r} takes a tensor code")
            term = decoder(argument)
            if families is None:
                return term
            return families.value(term, root)

        return decode
    if role == "decoder-law":
        decoder = cast(Mapping[str, Decoder], program.decoders)[owner]
        support = prepared_support(decoder, module.module)
        law_type = instance.entry.effect.arguments[1]
        if not isinstance(law_type, TypeApplication):
            raise TypeError(f"decoder law {owner!r} is not a checked law type")
        expected = sampled_element(law_type)
        if support.element != expected:
            raise TypeError(
                f"decoder {decoder.name!r} has no complete support of the checked type"
            )

        def law(argument: object, context: ClauseContext) -> FiniteSampleable:
            """Evaluate the prepared support at one checked embedding.

            Parameters
            ----------
            argument
                The embedding and the limit recorded in the checked module.
            context
                The invocation holding the producer's exact ownership assertion.

            Returns
            -------
            FiniteSampleable
                A freshly scored law with the checked nominal carrier.

            Raises
            ------
            TypeError
                If the surviving runtime argument has the wrong shape or a
                limit different from the prepared support.
            """
            if (
                not isinstance(argument, tuple)
                or len(argument) != 2
                or not isinstance(argument[0], torch.Tensor)
                or host_index(argument[1], "decoder support limit")
                != support.max_candidates
            ):
                raise TypeError(
                    f"decoder {decoder.name!r} does not match the checked support limit"
                )
            result = support.distribution(decoder, argument[0])
            # This producer owns the fresh log-mass tensor and the law only
            # reads it. The validated candidate terms are immutable machine
            # values. Native Random owns the draw effect and this result
            # carries no mutable backend override.
            context.attach(
                result,
                sampleable_type(support.element),
                role="finite-decoder-law",
                duplicable=True,
            )
            return result

        return law
    if role == "decoder-nll":
        decoder = cast(Mapping[str, Decoder], program.decoders)[owner]
        families = families_of(decoder.signature)

        def nll(argument: object, _context: ClauseContext) -> torch.Tensor:
            """Score one observed term and code as negative log likelihood.

            Parameters
            ----------
            argument
                A ``(term, code)`` pair supplied to the decoder likelihood.
            _context
                The enclosing clause context, unused by this pure host call.

            Returns
            -------
            torch.Tensor
                The decoder's negative log probability, retaining its
                autograd graph.

            Raises
            ------
            TypeError
                If ``argument`` is not a pair.
            """

            if not isinstance(argument, tuple) or len(argument) != 2:
                raise TypeError("decoder negative log likelihood takes (term, code)")
            term, code = argument
            if not isinstance(code, torch.Tensor):
                raise TypeError("decoder negative log likelihood takes a tensor code")
            return -decoder.log_prob(_as_term(term, families), code)

        return nll
    if role == "loss":
        signatures = [
            s
            for s in getattr(program, "syntaxes", {}).values()
            if isinstance(s, Signature)
        ]
        families = families_of(signatures[0]) if signatures else None
        return lambda argument, _context: _loss_value(
            program, name, _as_term(argument, families)
        )
    raise ValueError(f"unknown structural component role {role!r}")


def structural_runtime_provider(
    module: QiecModule,
    program: quivers.program.Program,
) -> StructuralRuntimeProvider:
    """Build the typed neural-attachment provider for a compiled module.

    Parameters
    ----------
    module
        The checked QIEC module whose structural instances need handlers.
    program
        The compiled container supplying the corresponding PyTorch objects.

    Returns
    -------
    StructuralRuntimeProvider
        A provider containing one validated runtime handler per structural
        instance.

    Raises
    ------
    TypeError
        If a structural component returns a type with no host validator.
    """

    types = StructuralRuntimeProvider(
        runtimes=(),
        term_types=MappingProxyType(module_families(module, program)),
        graph_types=_graph_types(module, program),
    )
    runtimes: list[RuntimeHandler] = []
    for instance in module.instances:
        if instance.origin.structural_path[:1] != ("structural",):
            continue
        result_type = instance.entry.effect.arguments[1]
        assert isinstance(result_type, TypeApplication)
        component_name = str(instance.origin.structural_path[2])
        validator = _validator_for(
            result_type,
            types,
            decoder_law=instance.origin.structural_path[1] == "decoder-law",
        )
        if validator is None:
            raise TypeError(
                f"structural component {component_name!r} has no validator for "
                f"{result_type!r}"
            )
        runtime = compute_handler(
            _component_function(program, module, instance),
            effect=instance.entry.effect,
            result_validator=validator,
            answer_type=result_type,
            key=f"structural-{instance.name}-{component_name}",
        )
        runtime = runtime.with_(
            definition=structural_handler_definition(
                instance.entry.effect,
                result_type,
                instance_name=instance.name,
                computation_name=component_name,
            )
        )
        runtimes.append(runtime)
    return types.with_(runtimes=tuple(runtimes))


_HAS_STRUCTURAL: InstanceTable[QiecModule, bool] = InstanceTable()


def structural_runtime_configuration(
    module: QiecModule,
    program: quivers.program.Program,
    name: str,
) -> RuntimeConfiguration:
    """Return the standard runtime configuration of one entry.

    A computation runs under its own default runtime
    ([`computation_runtime`][quivers.qiec.program_runtime.computation_runtime]),
    which serves every foreign handler it may install; a program's
    handlers are fixed by its run, so a program runs under the core
    provider alone. Either has the structural provider appended when the
    module has structural runtimes.

    Parameters
    ----------
    module
        The checked QIEC module whose entries may be invoked.
    program
        The compiled container supplying their PyTorch attachments.
    name
        The name of the computation being invoked.

    Returns
    -------
    RuntimeConfiguration
        The entry's default configuration, with the structural provider
        among its providers when the module has structural runtimes.
    """

    programs = {entry.computation for entry in module.entries}
    default = (
        RuntimeConfiguration()
        if any(c.name == name and c.id in programs for c in module.computations)
        else computation_runtime(module, name)
    )
    # A module fixes the set of instances. Host attachments may still
    # change, so cache only whether we need to inspect those attachments.
    structural = _HAS_STRUCTURAL.get(module)
    if structural is None:
        structural = any(
            i.origin.structural_path[:1] == ("structural",) for i in module.instances
        )
        _HAS_STRUCTURAL[module] = structural
    if not structural:
        return default
    provider = structural_runtime_provider(module, program)
    if not provider.runtimes:
        return default
    return default.with_(providers=(*default.providers, provider))


def host_arguments(
    module: QiecModule,
    program: quivers.program.Program,
    name: str,
    arguments: Sequence[object],
) -> tuple[object, ...]:
    """Read structural terms given to a computation as family values.

    A value of a signature's sort family is a structural `Term` at the
    host boundary; each argument whose parameter is such a family and which
    is given as a term is converted to the family's runtime value.

    Parameters
    ----------
    module
        The checked module.
    program
        The compiled program.
    name
        The computation's name.
    arguments
        Its host arguments.

    Returns
    -------
    tuple
        The arguments, terms converted.
    """
    if not getattr(program, "syntaxes", None):
        return tuple(arguments)
    computation = next((c for c in module.computations if c.name == name), None)
    if computation is None:
        return tuple(arguments)
    families = module_families(module, program)
    converted: list[object] = []
    for parameter, argument in zip(computation.parameters, arguments):
        found = (
            families.get(parameter.type.constructor.id)
            if isinstance(parameter.type, TypeApplication)
            else None
        )
        if found is not None and isinstance(argument, Term):
            converted.append(found[0].value(argument, found[1]))
        else:
            converted.append(argument)
    converted.extend(arguments[len(converted) :])
    return tuple(converted)


def host_result(
    module: QiecModule, program: quivers.program.Program, value: object
) -> object:
    """Read a family value returned to the host as a structural term.

    Parameters
    ----------
    module
        The checked module.
    program
        The compiled program.
    value
        A returned value.

    Returns
    -------
    object
        The structural term when the value belongs to a signature family,
        the value unchanged otherwise.
    """
    if not isinstance(value, RuntimeConstructor) or not isinstance(
        value.result_type, TypeApplication
    ):
        return value
    found = module_families(module, program).get(value.result_type.constructor.id)
    if found is None:
        return value
    return found[0].term(value)


def run_structural(
    module: QiecModule,
    program: quivers.program.Program,
    name: str,
    arguments: Sequence[object],
    *,
    fuel: int | None = None,
) -> ExecutionResult:
    """Run a structural computation through the compiled PyTorch attachments.

    Structural terms given for a family parameter are converted to family
    values; the result keeps the machine's representation.

    Parameters
    ----------
    module
        The checked QIEC module.
    program
        The classic compiled container supplying encoders, decoders, losses,
        and their learned tensors.
    name
        The structural computation name.
    arguments
        Its host arguments.
    fuel
        Optional reference-machine step budget.

    Returns
    -------
    ExecutionResult
        The typed result and trace. Torch tensor results retain their autograd
        graph back to the attached component parameters.

    Raises
    ------
    KeyError
        If ``name`` is not a structural computation.
    """

    computation = next(
        (
            item
            for item in module.computations
            if item.name == name and item.origin.structural_path[:1] == ("structural",)
        ),
        None,
    )
    if computation is None:
        raise KeyError(
            f"module {module.module!r} has no structural computation {name!r}"
        )
    return run_named(
        module,
        computation.name,
        host_arguments(module, program, name, arguments),
        runtime=structural_runtime_configuration(module, program, computation.name),
        fuel=fuel,
    )


__all__ = [
    "FiniteDecoderSupport",
    "PreparedDecoderSupport",
    "StructuralRuntimeProvider",
    "host_arguments",
    "host_result",
    "module_families",
    "prepared_support",
    "run_structural",
    "structural_handler_definition",
    "structural_runtime_configuration",
    "structural_runtime_provider",
]

# `quivers.program` imports this module to configure the entry points it
# runs, and the annotations above name its `Program`. The import binds the
# package path rather than the class and sits at the foot of the file, so
# whichever module loads first, the other finds every name it needs, and
# the annotations resolve once both have finished loading.
import quivers.program  # noqa: E402
