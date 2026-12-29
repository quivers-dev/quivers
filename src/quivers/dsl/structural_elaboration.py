"""Elaborate structural signatures, encoders, decoders, and losses into QIEC.

A term signature becomes its closed sort families (see
`quivers.structural.families`), one per object sort, and the generated term
operations of `quivers.dsl._signature_operations`, so its terms are ordinary
QIEC data that computations build, analyze by cases, and pass around. The
module's judgments over its signatures are checked here by
`quivers.dsl._object_languages.check_object_languages`, the check the
categorical compiler makes, so both routes accept the same rule sets. A
graph-shaped signature, whose values are graphs rather than terms, keeps an
opaque family indexed by its vertex kinds.

Encoders and decoders become typed computations between a signature's root
family and fixed-width real tensors. Their implementation remains a runtime
attachment: the core graph names the input, output, effect instance, and
call edges, while the PyTorch module and its learned tensors stay at the
provider boundary, which converts between family values and structural
terms.

The reconstruction form used by the term-autoencoder example is lowered as a
call from the loss to the encoder and the decoder's negative-log-likelihood
computation. Other loss bodies remain one typed host computation. Both forms
therefore expose the dependency in the core without serializing a Python
closure or a tensor parameter into the module.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

import didactic.api as dx

from quivers._values import OPAQUE_BY_IDENTITY, OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.dsl import ast_nodes as surface
from quivers.dsl.compiler._prelude import CompileError
from quivers.dsl._judgment_failures import declare_failures
from quivers.dsl._object_languages import check_object_languages, compile_theory
from quivers.structural.theories.theory import SignatureTheory
from quivers.dsl._signature_normalizer import NormalizerRefusal, SignatureNormalizer
from quivers.dsl._signature_operations import (
    NAMES_MEMBER,
    SignatureOperations,
)
from quivers.dsl.qiec_diagnostics import QiecDiagnosticError
from quivers.structural.signature import Signature
from quivers.dsl.compiler.structural import (
    constant_type_expressions,
    _decoder_support_limit,
    _signature_from_declaration,
)
from quivers.qiec.builtins import COMPUTE_APPLY, COMPUTE_EFFECT
from quivers.qiec.canonical import LOG_WEIGHT, sampleable_type, tensor_type
from quivers.qiec.checking import ComputationSignature
from quivers.qiec.declarations import FamilyDecl
from quivers.qiec.effects import EffectRequest, EffectRow, HandlerDef, SiteProvenance
from quivers.qiec.identifiers import ComputationId, FamilyId
from quivers.qiec.kinds import NAT, IndexBinder, UserIndexSort
from quivers.qiec.module import NamedComputation, NamedEffectInstance
from quivers.qiec.names import member_name
from quivers.structural.runtime import structural_handler_definition
from quivers.structural.families import (
    SignatureFamilies,
    SignatureFamilyError,
    signature_families,
)
from quivers.qiec.terms import (
    Bind,
    Call,
    Handle,
    LiteralValue,
    Perform,
    Return,
    TupleValue,
    Value,
    Var,
)
from quivers.qiec.types import (
    INT,
    REAL,
    IndexConstructor,
    IndexLiteral,
    TypeApplication,
    TypeExpr,
    product_type,
)
from quivers.qiec.effects import instantiate_effect
from quivers.qiec.terms import Local

if TYPE_CHECKING:
    from quivers.dsl.qiec_lowering import _Elaborator


class _StructuralSignature(QiecModel):
    """One signature's families, or a graph signature's opaque family.

    Parameters
    ----------
    declaration
        The source signature.
    root
        The principal object sort or vertex kind.
    families
        The sort families of a term signature, ``None`` for a graph.
    graph
        The opaque family of a graph signature, indexed by its vertex kinds.
    sort
        The index sort of the vertex kinds of a graph signature.
    operations
        The generated term operations of a term signature.
    normalizer
        The generated normalizer of its oriented rules, if it has any.
    normalizer_refusal
        Why equations with no generated normalizer have none; empty for a
        syntax with a normalizer or without equations.
    theory
        The checked theory of its equations, if it declares any.
    """

    declaration: surface.SyntaxDecl = dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    root: str
    families: SignatureFamilies | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    graph: FamilyDecl | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    sort: UserIndexSort | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    operations: SignatureOperations | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    normalizer: SignatureNormalizer | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )
    normalizer_refusal: str = ""
    theory: SignatureTheory | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_IDENTITY
    )

    def term(self, sort: str | None = None) -> TypeApplication:
        """Return the type of terms of one declared sort.

        Parameters
        ----------
        sort
            The sort name, or the principal sort when omitted.

        Returns
        -------
        TypeApplication
            The sort's family for a term signature, or the opaque graph
            family at that vertex kind.
        """
        name = self.root if sort is None else sort
        if self.families is not None:
            return self.families.type_of(name)
        assert self.graph is not None and self.sort is not None
        return TypeApplication(
            constructor=self.graph.type_constructor,
            arguments=(IndexConstructor(name=name, arguments=(), sort=self.sort),),
        )


class _StructuralComponent(QiecModel):
    """A host-backed computation and its lexical ``Compute`` instance."""

    declaration: surface.EncoderDecl | surface.DecoderDecl | surface.LossDecl = (
        dx.field(opaque=True, extras=OPAQUE_BY_IDENTITY)
    )
    name: str
    role: str
    argument: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    result: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    instance: NamedEffectInstance = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    handler: HandlerDef = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    signature: ComputationSignature | None = dx.field(
        default=None, opaque=True, extras=OPAQUE_BY_VALUE
    )
    support_limit: int | None = None


def _option_number(options: tuple[surface.OptionEntry, ...], key: str) -> int | None:
    """Read an integral numeric option.

    Parameters
    ----------
    options
        The source option entries.
    key
        The option name.

    Returns
    -------
    int or None
        The value when present and integral.
    """

    for entry in options:
        if entry.key == key and isinstance(entry.value, surface.OptionNumber):
            value = float(entry.value.value)
            return int(value) if value.is_integer() else None
    return None


def _root_sort(declaration: surface.SyntaxDecl) -> str:
    """A signature's principal object sort.

    Parameters
    ----------
    declaration : surface.SyntaxDecl
        The signature.

    Returns
    -------
    str
        The first object sort it declares, else the first one it inherits;
        without object sorts, its first sort or vertex kind.
    """
    parts = (declaration, *declaration.bases)
    sorts = [sort for part in parts for sort in part.sorts]
    kinds = [kind for part in parts for kind in part.vertex_kinds]
    objects = [sort for sort in sorts if sort.kind == "object"]
    return next((item.name for item in (*objects, *sorts, *kinds)), "Value")


def _component_dim(
    declaration: surface.EncoderDecl | surface.DecoderDecl,
    signature: surface.SyntaxDecl,
    root: str,
) -> int:
    """Resolve the fixed code width visible at the QIEC boundary."""

    for item in declaration.dims:
        if item.sort == root:
            return item.dim
    option_dim = _option_number(declaration.options, "dim")
    if option_dim is not None:
        return option_dim
    for sort in (*signature.sorts, *signature.vertex_kinds):
        if sort.name == root:
            declared = _option_number(sort.options, "dim")
            if declared is not None:
                return declared
    # The classic compiler reports the missing dimension before it asks for
    # the QIEC projection. This fallback keeps direct structural inspection
    # total while giving the unresolved boundary a concrete checked type.
    return 1


def _reconstruction_loss(
    declaration: surface.LossDecl,
) -> tuple[str, str] | None:
    """Recognize ``-Dec.log_prob(term, Enc(term))``.

    Parameters
    ----------
    declaration
        The loss declaration.

    Returns
    -------
    tuple[str, str] or None
        The encoder and decoder names, respectively.
    """

    body = declaration.body
    if not isinstance(body, surface.LetExprUnaryOp) or body.op != "-":
        return None
    method = body.operand
    if not isinstance(method, surface.LetExprMethodCall):
        return None
    if method.method != "log_prob" or len(method.args) != 2:
        return None
    if not isinstance(method.receiver, surface.LetExprVar):
        return None
    term, encoded = method.args
    if not isinstance(term, surface.LetExprVar) or term.name != "term":
        return None
    if (
        not isinstance(encoded, surface.LetExprCall)
        or encoded.arg_names
        or len(encoded.args) != 1
    ):
        return None
    encoded_term = encoded.args[0]
    if not isinstance(encoded_term, surface.LetExprVar) or encoded_term.name != "term":
        return None
    return encoded.func, method.receiver.name


class _StructuralElaboration:
    """Mixin implementing the structural QIEC declaration passes."""

    def _declare_structural_declarations(self: _Elaborator) -> None:
        """Declare indexed term families and host-computation instances."""

        signatures: dict[str, _StructuralSignature] = {}
        # a constant of a later signature may name a sort of an earlier one
        self._structural_signatures = signatures
        for declaration in self._items(surface.SyntaxDecl):
            if any(part.vertex_kinds or part.edge_kinds for part in declaration.parts):
                signatures[declaration.name] = self._declare_graph_signature(
                    declaration
                )
                continue
            signatures[declaration.name] = self._declare_term_signature(declaration)
        self._check_object_languages(signatures)

        declarations = tuple(
            item
            for item in self.statements
            if isinstance(item, surface.EncoderDecl | surface.DecoderDecl)
        )
        if declarations:
            self.effects.setdefault("Compute", COMPUTE_EFFECT)

        components: dict[str, _StructuralComponent] = {}
        for declaration in declarations:
            structural = signatures.get(declaration.signature)
            if structural is None:
                continue
            if structural.families is not None:
                role: Literal["encoder", "decoder"] = (
                    "encoder"
                    if isinstance(declaration, surface.EncoderDecl)
                    else "decoder"
                )
                refusal = structural.families.signature.neural_refusal(role)
                if refusal is not None:
                    self._fail(
                        declaration,
                        f"{role} {declaration.name!r}: {refusal}",
                        code="qiec-kind",
                    )
            width = _component_dim(
                declaration,
                structural.declaration,
                structural.root,
            )
            code = tensor_type(REAL, (IndexLiteral(value=width, sort=NAT),))
            if isinstance(declaration, surface.EncoderDecl):
                self._structural_component(
                    components,
                    declaration,
                    declaration.name,
                    "encoder",
                    structural.term(),
                    code,
                )
            else:
                self._structural_component(
                    components,
                    declaration,
                    declaration.name,
                    "decoder",
                    code,
                    structural.term(),
                )
                self._structural_component(
                    components,
                    declaration,
                    member_name(declaration.name, "nll"),
                    "decoder-nll",
                    product_type(structural.term(), code),
                    LOG_WEIGHT,
                )
                self._declare_decoder_law(components, declaration, structural, code)

        for declaration in self._items(surface.LossDecl):
            recognized = _reconstruction_loss(declaration)
            if recognized is not None and all(
                name in components
                for name in (recognized[0], member_name(recognized[1], "nll"))
            ):
                continue
            if not signatures:
                continue
            structural = next(iter(signatures.values()))
            self.effects.setdefault("Compute", COMPUTE_EFFECT)
            self._structural_component(
                components,
                declaration,
                declaration.name,
                "loss",
                structural.term(),
                LOG_WEIGHT,
            )
        self._structural_components = components

    def _check_object_languages(
        self: _Elaborator, signatures: dict[str, _StructuralSignature]
    ) -> None:
        """Check the module's judgments as the categorical compiler does.

        The judgments are built, bound to the theories of the signatures'
        equations, and checked against the lexicons they name, by the same
        `quivers.dsl._object_languages.check_object_languages` the
        categorical compiler calls, so the two routes accept the same rule
        sets.

        Parameters
        ----------
        signatures : dict of str to _StructuralSignature
            The declared signatures.

        Raises
        ------
        QiecDiagnosticError
            Under the refusal's own code, at the rule, judgment, or lexical entry
            the check refuses.
        """
        declarations = tuple(
            statement
            for statement in self.statements
            if isinstance(statement, surface.JudgmentDecl)
        )
        if not declarations:
            return
        try:
            self._judgment_systems = check_object_languages(
                declarations,
                self.statements,
                {
                    name: _signature_from_declaration(structural.declaration)
                    for name, structural in signatures.items()
                },
                {
                    name: structural.theory
                    for name, structural in signatures.items()
                    if structural.theory is not None
                },
            )
        except CompileError as error:
            self._fail(error, error.message, code=error.code)
        declare_failures(self, self._judgment_systems)

    def _declare_term_signature(
        self: _Elaborator, declaration: surface.SyntaxDecl
    ) -> _StructuralSignature:
        """Declare a term signature's sort families and their constructors.

        Parameters
        ----------
        declaration
            The signature.

        Returns
        -------
        _StructuralSignature
            Its families and generated operations.
        """
        runtime, families = self._signature_families(declaration)
        for sort, family in families.families.items():
            if not families.declares(sort):
                continue
            if family.name in self.families:
                self._fail(
                    declaration,
                    f"family {family.name!r} of signature {declaration.name!r} is "
                    "already declared",
                    code="qiec-duplicate",
                )
            self.families[family.name] = family
        declared = {
            family.id
            for sort, family in families.families.items()
            if families.declares(sort)
        }
        for constructor in families.constructors.values():
            if constructor.family not in declared:
                continue
            key = constructor.name
            if key in self.constructors:
                owner = next(
                    f for f in families.families.values() if f.id == constructor.family
                )
                key = member_name(owner.name, constructor.name)
            self.constructors[key] = constructor
        self.constructor_bindings.update(families.bindings)
        self.vocabulary_checks.update(
            dict.fromkeys(families.vocabulary_fields, families)
        )
        operations = SignatureOperations(
            self,
            families,
            declaration,
            provided=frozenset(
                statement.name
                for statement in self.statements
                if isinstance(statement, surface.QiecComputationDecl)
            ),
            spellings={entry.flat: entry.written for entry in self.source.spellings},
        )
        theory: SignatureTheory | None = None
        try:
            theory = compile_theory(declaration, runtime)
        except CompileError as error:
            self._fail(
                error if error.line else declaration, error.message, code=error.code
            )
        normalizer, normalizer_refusal = self._rule_normalizer(operations, theory)
        if operations.printable:
            names = operations.names_family
            if names.name in self.families:
                self._fail(
                    declaration,
                    f"syntax {declaration.name!r} declares a sort {NAMES_MEMBER!r}, "
                    f"whose family {names.name!r} is the family of the display "
                    "names `show` gives bound variables, generated because every "
                    "data sort holds strings or integers; rename the sort",
                    code="qiec-duplicate",
                )
            self.families[names.name] = names
            for constructor in operations.names_constructors():
                self.constructors[constructor.name] = constructor
        return _StructuralSignature(
            declaration=declaration,
            root=_root_sort(declaration),
            families=families,
            operations=operations,
            normalizer=normalizer,
            normalizer_refusal=normalizer_refusal,
            theory=theory,
        )

    def _rule_normalizer(
        self: _Elaborator,
        operations: SignatureOperations,
        theory: SignatureTheory | None,
    ) -> tuple[SignatureNormalizer | None, str]:
        """Declare the normalizer of a syntax's rules, where it has one.

        The normalizer is generated for the rule sets its matching covers
        (`SignatureNormalizer`). The host theory decides the rest, and their
        syntax declares no ``normalize`` computation.

        Parameters
        ----------
        operations : SignatureOperations
            The syntax's operations.
        theory : SignatureTheory or None
            The theory of its equations.

        Returns
        -------
        tuple[SignatureNormalizer or None, str]
            The normalizer with its step families declared, or ``None`` with
            the reason there is none.
        """
        if theory is None:
            return None, ""
        if not theory.rules.rules:
            return None, "none of its equations is oriented with `~>`"
        if not operations.comparable:
            return None, "the terms of one of its sorts cannot be compared"
        try:
            normalizer = SignatureNormalizer(operations, theory)
        except NormalizerRefusal as refusal:
            return None, str(refusal)
        for sort in operations.sorts:
            step = normalizer.step_family(sort)
            self.families[step.name] = step
            for constructor in normalizer.step_constructors(sort):
                self.constructors[constructor.name] = constructor
        return normalizer, ""

    def _declare_registered_normalizers(self: _Elaborator) -> None:
        """Declare the normalizers that wait for a constant's constructors.

        A syntax is declared before the constructors of the module's families,
        so a constant compared by its constructors and fields has no equality
        there. The registry holds the constructors, and the syntax's rules
        get their normalizer from it.
        """
        declared = False
        for name, structural in self._structural_signatures.items():
            operations = structural.operations
            if operations is None or structural.normalizer is not None:
                continue
            normalizer, refusal = self._rule_normalizer(operations, structural.theory)
            declared = declared or normalizer is not None
            self._structural_signatures[name] = structural.with_(
                normalizer=normalizer, normalizer_refusal=refusal
            )
        if declared:
            self._build_registry()

    def _signature_families(
        self: _Elaborator, declaration: surface.SyntaxDecl
    ) -> tuple[Signature, SignatureFamilies]:
        """The signature a syntax declares, and its sorts as families.

        Parameters
        ----------
        declaration : surface.SyntaxDecl
            The syntax.

        Returns
        -------
        tuple[Signature, SignatureFamilies]
            The signature, and its families with the variable constructors
            each field binds and the vocabulary each field is closed by.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-kind`` if the declaration is not a signature.
        """
        try:
            runtime = _signature_from_declaration(declaration)
        except CompileError as error:
            self._fail(
                error if error.line else declaration, error.message, code=error.code
            )
        constants = self._constant_types(declaration, runtime)
        try:
            families = signature_families(runtime, self.source.module_name, constants)
            families.registry
        except CompileError as error:
            self._fail(
                error if error.line else declaration, error.message, code=error.code
            )
        except (SignatureFamilyError, ValueError) as error:
            self._fail(declaration, str(error), code="qiec-kind")
        return runtime, families

    def _read_signatures(self: _Elaborator) -> None:
        """Read what a checked module's syntaxes say of their constructors.

        The variable constructors each field binds and the vocabulary that
        closes a field are part of the syntax, and a checked module keeps
        its families alone.

        Raises
        ------
        QiecDiagnosticError
            If a declaration is not a signature.
        """
        for statement in self.statements:
            if isinstance(statement, surface.SyntaxDecl):
                _, families = self._signature_families(statement)
                self.constructor_bindings.update(families.bindings)
                self.vocabulary_checks.update(
                    dict.fromkeys(families.vocabulary_fields, families)
                )

    def _constant_types(
        self: _Elaborator, declaration: surface.SyntaxDecl, runtime: Signature
    ) -> tuple[tuple[str, TypeExpr], ...]:
        """Resolve the declared type of every constant sort of a signature.

        A constant is a data sort whose ``type`` option names a type other
        than ``Int``, ``String`` and ``Real``, or a type a constructor
        argument names directly, such as another syntax's sort
        (`quivers.structural.signature.Sort.constant`). Its type is
        resolved in the declaring module, closed, and must not be one of
        the signature's own sorts, whose terms its binders reach.

        Parameters
        ----------
        declaration : surface.SyntaxDecl
            The signature's source declaration.
        runtime : Signature
            The signature built from it.

        Returns
        -------
        tuple of (str, TypeExpr)
            Each constant sort with its type, in sort order.

        Raises
        ------
        QiecDiagnosticError
            At the ``type`` option or the constructor: with code
            ``qiec-kind`` for a sort of the signature itself, and with the
            type's own refusal's code for one that is unknown or open.
        """
        written = constant_type_expressions(declaration)
        own = {
            member_name(part.name, sort.name)
            for part in declaration.parts
            for sort in part.sorts
        }
        resolved: list[tuple[str, TypeExpr]] = []
        for sort in runtime.sorts_t:
            if sort.constant is None:
                continue
            expression = written[sort.name]
            if sort.constant in own:
                self._fail(
                    expression,
                    f"syntax {declaration.name!r}: {sort.constant} is a sort of "
                    "this syntax; write its name as the `sorts` block declares it",
                    code="qiec-kind",
                )
            try:
                type_ = self._lower_type(expression, ())
            except QiecDiagnosticError as error:
                stated = any(
                    item.name == sort.name
                    for part in declaration.parts
                    for item in part.sorts
                )
                self._fail(
                    expression,
                    (
                        f"syntax {declaration.name!r}: sort {sort.name!r}: a data "
                        "sort holds Int, String, Real values or the values of a "
                        f"type in scope, and {sort.constant} is none: "
                        f"{error.message}"
                    )
                    if stated
                    else (
                        f"syntax {declaration.name!r}: a constructor takes "
                        f"{sort.name!r}, which is neither a sort of the "
                        f"signature's `sorts` block nor a type in scope: "
                        f"{error.message}"
                    ),
                    code=error.code,
                )
            if isinstance(type_, TypeApplication) and type_.constructor.name in own:
                self._fail(
                    expression,
                    f"syntax {declaration.name!r}: {sort.constant} is a sort of "
                    "this syntax; write its name as the `sorts` block declares it",
                    code="qiec-kind",
                )
            resolved.append((sort.name, type_))
        return tuple(resolved)

    def _declare_graph_signature(
        self: _Elaborator, declaration: surface.SyntaxDecl
    ) -> _StructuralSignature:
        """Declare a graph signature's opaque family over its vertex kinds.

        Parameters
        ----------
        declaration
            The signature.

        Returns
        -------
        _StructuralSignature
            Its opaque family.
        """
        names = tuple(
            item.name
            for part in declaration.parts
            for item in (*part.sorts, *part.vertex_kinds)
        )
        sort_name = member_name(declaration.name, "Kind")
        sort = UserIndexSort(
            name=sort_name, constructors=names, arities=tuple(0 for _ in names)
        )
        family_name = member_name(declaration.name, "Graph")
        family = FamilyDecl(
            id=FamilyId.owned(
                self.source.module_name, family_name, "family", family_name
            ),
            name=family_name,
            parameters=(),
            indices=(IndexBinder(name="sort", sort=sort, refinable=True),),
            constructors=(),
            closed=False,
        )
        self.index_sorts[sort_name] = sort
        self.families[family_name] = family
        return _StructuralSignature(
            declaration=declaration,
            root=_root_sort(declaration),
            graph=family,
            sort=sort,
        )

    def _declare_decoder_law(
        self: _Elaborator,
        components: dict[str, _StructuralComponent],
        declaration: surface.DecoderDecl,
        structural: _StructuralSignature,
        code: TypeExpr,
    ) -> None:
        """Declare a bounded decoder's law over its root sort's family.

        Parameters
        ----------
        components
            The structural components declared so far.
        declaration
            The decoder.
        structural
            Its signature.
        code
            The code type.
        """
        try:
            limit = _decoder_support_limit(declaration)
        except CompileError as error:
            self._fail(declaration, str(error), code=error.code)
        except (TypeError, ValueError, dx.ValidationError) as error:
            self._fail(declaration, str(error), code="qiec-value")
        if limit is None:
            return
        families = structural.families
        if families is None or not families.signature.is_first_order():
            self._fail(
                declaration,
                "a decoder's finite support enumerates closed terms, which needs a "
                "first-order term signature",
                code="qiec-kind",
            )
        self._structural_component(
            components,
            declaration,
            member_name(declaration.name, "law"),
            "decoder-law",
            code,
            sampleable_type(structural.term()),
            support_limit=limit,
        )

    def _structural_component(
        self: _Elaborator,
        components: dict[str, _StructuralComponent],
        declaration: surface.EncoderDecl | surface.DecoderDecl | surface.LossDecl,
        name: str,
        role: str,
        argument: TypeExpr,
        result: TypeExpr,
        *,
        support_limit: int | None = None,
    ) -> None:
        """Declare one component's specialized ``Compute`` instance."""

        domain = product_type(argument, INT) if support_limit is not None else argument
        effect = COMPUTE_EFFECT.apply((domain, result))
        instance_name = member_name(name, "compute")
        path = ("structural", role, name, "instance", declaration.name)
        entry = instantiate_effect(
            effect,
            module=self.source.module_name,
            lexical_path=path,
        )
        instance = NamedEffectInstance(
            name=instance_name,
            entry=entry,
            origin=self._origin(
                declaration,
                path,
                "effect-instance",
            ),
        )
        self.instances[instance_name] = instance
        handler = structural_handler_definition(
            instance.entry.effect,
            result,
            instance_name=instance_name,
            computation_name=name,
        )
        self.handlers[handler.name] = handler
        components[name] = _StructuralComponent(
            declaration=declaration,
            name=name,
            role=role,
            argument=argument,
            result=result,
            instance=instance,
            handler=handler,
            support_limit=support_limit,
        )

    def _declare_structural_signatures(self: _Elaborator) -> None:
        """Register every structural computation signature.

        The generated term operations of each term signature are
        registered first, then the encoder, decoder, and loss components.
        """
        _declare_term_operations(self)
        for structural in self._structural_signatures.values():
            if structural.operations is not None:
                structural.operations.declare_scope_checks()
                _register_term_operations(
                    self, structural.declaration, structural.operations
                )

        for component in getattr(self, "_structural_components", {}).values():
            signature = ComputationSignature(
                id=ComputationId.owned(
                    self.source.module_name,
                    component.name,
                    "computation",
                    component.name,
                ),
                name=component.name,
                telescope=(),
                parameters=(component.argument,),
                result=component.result,
                effects=EffectRow(),
            )
            self.registry.register_computation(signature)
            self.computation_signatures[component.name] = signature
            self._structural_components[component.name] = component.with_(
                signature=signature
            )

        for declaration in self._items(surface.LossDecl):
            recognized = _reconstruction_loss(declaration)
            if recognized is None:
                continue
            encoder = self._structural_components.get(recognized[0])
            decoder = self._structural_components.get(member_name(recognized[1], "nll"))
            if encoder is None or decoder is None:
                continue
            signature = ComputationSignature(
                id=ComputationId.owned(
                    self.source.module_name,
                    declaration.name,
                    "computation",
                    declaration.name,
                ),
                name=declaration.name,
                telescope=(),
                parameters=(encoder.argument,),
                result=LOG_WEIGHT,
                effects=EffectRow(),
            )
            self.registry.register_computation(signature)
            self.computation_signatures[declaration.name] = signature

    def _check_constant_equality(
        self: _Elaborator,
        declaration: surface.SyntaxDecl,
        operations: SignatureOperations,
    ) -> None:
        """Require decidable equality of every constant's type.

        A syntax compares, rewrites and unifies terms by equality, which
        compares a constant's values as ``==`` compares them: by the
        structural equality of a closed exact family, or by the type's
        ``eq`` instance.

        Parameters
        ----------
        declaration : surface.SyntaxDecl
            The signature's source declaration.
        operations : SignatureOperations
            Its operations, which hold the resolved constants.

        Raises
        ------
        QiecDiagnosticError
            With code ``qiec-type`` at the ``type`` option or the
            constructor, naming the type and the missing ``eq`` instance.
        """
        written = constant_type_expressions(declaration)
        for sort, type_ in operations.constants.items():
            if operations.has_equality(type_):
                continue
            shown = operations.signature.sorts[sort].constant
            self._fail(
                written[sort],
                f"syntax {declaration.name!r}: sort {sort!r} holds values of "
                f"{shown}, whose equality is not decidable: it is not a closed "
                f"family of exact values, and no instance {shown}.eq is declared "
                f"or derived; derive Eq for {shown}",
                code="qiec-type",
            )

    def _declare_structural_computations(
        self: _Elaborator,
    ) -> tuple[NamedComputation, ...]:
        """Build the structural component and loss bodies."""

        from quivers.dsl._judgment_queries import judgment_queries

        computations = list(
            judgment_queries(self, getattr(self, "_judgment_systems", {}))
        )
        for structural in getattr(self, "_structural_signatures", {}).values():
            if structural.operations is not None:
                computations.extend(structural.operations.bodies())
        for component in getattr(self, "_structural_components", {}).values():
            assert component.signature is not None
            argument = Local(name="argument", type=component.argument)
            operand: Value = Var(local=argument)
            if component.support_limit is not None:
                operand = TupleValue(
                    items=(
                        operand,
                        LiteralValue(type=INT, value=component.support_limit),
                    ),
                    result_type=product_type(component.argument, INT),
                )
            request = EffectRequest(
                instance=component.instance.entry.instance,
                effect=component.instance.entry.effect,
                operation=COMPUTE_APPLY,
                static_arguments=(),
                arguments=(operand,),
                result_type=component.result,
                origin=SiteProvenance(
                    origin=self._origin(
                        component.declaration,
                        ("structural", component.role, component.name, "apply"),
                        "effect-request",
                    )
                ),
            )
            computations.append(
                self._checked_computation(
                    component.signature,
                    (argument,),
                    Handle(
                        instance=component.instance.entry.instance,
                        handler=component.handler.id,
                        computation=Perform(request=request),
                        static_arguments=(),
                    ),
                    component.declaration,
                    ("structural", component.role, component.name),
                )
            )

        for declaration in self._items(surface.LossDecl):
            recognized = _reconstruction_loss(declaration)
            if recognized is None:
                continue
            encoder = self._structural_components.get(recognized[0])
            decoder = self._structural_components.get(member_name(recognized[1], "nll"))
            signature = self.computation_signatures.get(declaration.name)
            if encoder is None or decoder is None or signature is None:
                continue
            assert encoder.signature is not None and decoder.signature is not None
            term = Local(name="term", type=encoder.argument)
            code = Local(name="code", type=encoder.result)
            loss = Local(name="loss", type=LOG_WEIGHT)
            body = Bind(
                binder=code,
                first=Call(
                    callee=encoder.signature.id,
                    name=encoder.name,
                    static_arguments=(),
                    arguments=(Var(local=term),),
                    result_type=encoder.result,
                    effects=encoder.signature.effects,
                    origin=self._origin(
                        declaration,
                        ("structural", "loss", declaration.name, "encoder"),
                        "call",
                    ),
                ),
                then=Bind(
                    binder=loss,
                    first=Call(
                        callee=decoder.signature.id,
                        name=decoder.name,
                        static_arguments=(),
                        arguments=(
                            TupleValue(
                                items=(Var(local=term), Var(local=code)),
                                result_type=decoder.argument,
                            ),
                        ),
                        result_type=LOG_WEIGHT,
                        effects=decoder.signature.effects,
                        origin=self._origin(
                            declaration,
                            ("structural", "loss", declaration.name, "decoder"),
                            "call",
                        ),
                    ),
                    then=Return(value=Var(local=loss)),
                ),
            )
            computations.append(
                self._checked_computation(
                    signature,
                    (term,),
                    body,
                    declaration,
                    ("structural", "loss", declaration.name),
                )
            )
        return tuple(computations)


def _declare_term_operations(elaborator: _Elaborator) -> None:
    """Register the operations and the normalizer of each term signature, once.

    A computation a rule evaluates may call them, so they are declared
    before the first such computation is lowered.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator, whose term signatures are declared.
    """
    if elaborator._term_operations_declared:
        return
    elaborator._term_operations_declared = True
    for structural in elaborator._structural_signatures.values():
        operations = structural.operations
        if operations is None:
            continue
        if not elaborator.source.phase_one:
            elaborator._check_constant_equality(structural.declaration, operations)
        operations.declare_all()
        if structural.normalizer is not None:
            structural.normalizer.declare_all()
        _register_term_operations(elaborator, structural.declaration, operations)


def _register_term_operations(
    elaborator: _Elaborator,
    declaration: surface.SyntaxDecl,
    operations: SignatureOperations,
) -> None:
    """Register the declared operations of a signature not yet registered.

    Parameters
    ----------
    elaborator : _Elaborator
        The elaborator.
    declaration : surface.SyntaxDecl
        The signature's source declaration.
    operations : SignatureOperations
        Its operations.

    Raises
    ------
    QiecDiagnosticError
        With code ``qiec-duplicate`` if another computation has the name
        of one.
    """
    for signature in operations.signatures.values():
        known = elaborator.computation_signatures.get(signature.name)
        if known is signature:
            continue
        if known is not None:
            elaborator._fail(
                declaration,
                f"generated operation {signature.name!r} is already declared",
                code="qiec-duplicate",
            )
        elaborator.registry.register_computation(signature)
        elaborator.computation_signatures[signature.name] = signature


__all__ = []
