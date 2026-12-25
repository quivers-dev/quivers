"""Notation scoping across modules.

Notations are module items: a module exports a notation like any other
declaration, and an importer activates it with ``open notation``, naming
the notation (bare when it is the module's own or imported by name,
qualified by an import otherwise) or a module, whose exported notations
all become active. Activation lasts to the end of the module and never
leaks into importers, so two libraries may use the same tokens.

Static interpretation resolves this per module, before the module graph
is flattened: each ``open notation`` records the flat names of the
notations it activates, each quotation records the notations active where
it stands, and each relation between productions of different notations
names them by flat name. The flat program's quotations then elaborate the
same wherever their module ends up.
"""

from __future__ import annotations

from collections.abc import Sequence

import didactic.api as dx


from quivers.dsl.ast_nodes import Statement, SyntaxDecl, TestDecl
from quivers.dsl.ast_nodes.notation import (
    NameSpelling,
    NameSpellingsDecl,
    NotationDecl,
    NotationRelation,
    OpenNotationDecl,
    QiecQuotation,
    QiecQuotationPattern,
)
from quivers.dsl.modules.identity import ModuleIdentity, flat_name
from quivers.dsl.modules.interface import ModuleInterface
from quivers.dsl.modules.resolve import CheckedModule
from quivers.dsl.notation.syntax_values import SyntaxValue
from quivers.dsl.notation.table import fail
from quivers.qiec.names import member_name, split_module

NOTATION_KIND = "notation"
"""The declaration kind of a notation."""


class ModuleNotations:
    """Resolve notation references in one module of a graph.

    Parameters
    ----------
    checked : CheckedModule
        The module, resolved against its dependencies.
    interfaces : dict[ModuleIdentity, ModuleInterface]
        Every module's interface.
    root : ModuleIdentity
        The program's root module.
    """

    def __init__(
        self,
        checked: CheckedModule,
        interfaces: dict[ModuleIdentity, ModuleInterface],
        root: ModuleIdentity,
    ) -> None:
        self.checked = checked
        self.interfaces = interfaces
        self.root = root
        self.file = checked.source.label

    def flat(self, module: ModuleIdentity, name: str) -> str:
        """The flat-program name of a module's declaration.

        Parameters
        ----------
        module : ModuleIdentity
            The declaring module.
        name : str
            The name in it.

        Returns
        -------
        str
            The bare name in the root module, ``module:name`` elsewhere.
        """
        if module == self.root:
            return name
        return flat_name(module, name)

    def exported(self, module: ModuleIdentity) -> tuple[str, ...]:
        """The flat names of the notations a module exports.

        Parameters
        ----------
        module : ModuleIdentity
            The module.

        Returns
        -------
        tuple[str, ...]
            In declaration order.
        """
        return tuple(
            self.flat(entry.origin, entry.origin_name)
            for entry in self.interfaces[module].entries
            if NOTATION_KIND in entry.kinds
        )

    def resolve(self, target: str, line: int, col: int) -> tuple[str, ...]:
        """The notations a reference names.

        Parameters
        ----------
        target : str
            A notation (bare, or qualified by an import) or a module.
        line, col : int
            Where it is written.

        Returns
        -------
        tuple[str, ...]
            The flat names of the notations.

        Raises
        ------
        QiecDiagnosticError
            If the reference names no notation and no imported module.
        """
        own = {
            item.name
            for item in self.checked.names.declarations
            if item.kind == NOTATION_KIND
        }
        if target in own:
            return (self.flat(self.checked.identity, target),)
        for resolved in self.checked.imports:
            record = resolved.record
            names = {record.path} | ({record.alias} if record.alias else set())
            if target in names:
                found = self.exported(resolved.module)
                if not found:
                    raise fail(
                        f"module {record.path} exports no notation",
                        file=self.file,
                        line=line,
                        col=col,
                    )
                return found
            for prefix in names:
                if target.startswith(f"{prefix}."):
                    entry = self.interfaces[resolved.module].get(
                        target[len(prefix) + 1 :]
                    )
                    if entry is not None and NOTATION_KIND in entry.kinds:
                        return (self.flat(entry.origin, entry.origin_name),)
            selected = {item.name for item in record.items or ()}
            if target in selected:
                entry = self.interfaces[resolved.module].get(target)
                if entry is not None and NOTATION_KIND in entry.kinds:
                    return (self.flat(entry.origin, entry.origin_name),)
        for opened in self.checked.names.opens:
            for resolved in self.checked.imports:
                record = resolved.record
                if opened.module not in (record.path, record.alias):
                    continue
                entry = self.interfaces[resolved.module].get(target)
                if entry is not None and NOTATION_KIND in entry.kinds:
                    return (self.flat(entry.origin, entry.origin_name),)
        raise fail(
            f"`{target}` names no notation and no imported module",
            file=self.file,
            line=line,
            col=col,
        )

    def relation(
        self, notation: NotationDecl, relation: NotationRelation
    ) -> NotationRelation:
        """A relation with its other notations' productions named by flat name.

        Parameters
        ----------
        notation : NotationDecl
            The declaring notation.
        relation : NotationRelation
            One of its relations.

        Returns
        -------
        NotationRelation
            The relation; a bare production name stays bare (a production
            of the declaring notation).

        Raises
        ------
        QiecDiagnosticError
            If a qualified production's notation does not resolve to one
            notation.
        """
        own = {production.name for production in notation.productions}

        def qualify(reference: str) -> str:
            if reference in own or "." not in reference:
                return reference
            target, _, production = reference.rpartition(".")
            found = self.resolve(target, relation.line, relation.col)
            if len(found) != 1:
                raise fail(
                    f"`{target}` names a module; qualify `{production}` by its notation",
                    file=self.file,
                    line=relation.line,
                    col=relation.col,
                )
            return member_name(found[0], production)

        return relation.with_(
            left=qualify(relation.left), right=qualify(relation.right)
        )


def _scope_quotations(node: SyntaxValue, active: tuple[str, ...]) -> SyntaxValue:
    """Record the active notations on every quotation below a node.

    Parameters
    ----------
    node : SyntaxValue
        A syntax node, a tuple of them, or a leaf.
    active : tuple[str, ...]
        The active notations.

    Returns
    -------
    SyntaxValue
        The node with its quotations scoped.
    """
    if isinstance(node, tuple):
        items = tuple(_scope_quotations(item, active) for item in node)
        return node if all(a is b for a, b in zip(items, node, strict=True)) else items
    if isinstance(node, QiecQuotation | QiecQuotationPattern):
        node = node.with_(notations=active, scoped=True)
    if not isinstance(node, dx.Model):
        return node
    changes: dict[str, SyntaxValue] = {}
    for name in type(node).__field_specs__:
        value = getattr(node, name)
        scoped = _scope_quotations(value, active)
        if scoped is not value:
            changes[name] = scoped
    return node.with_(**changes) if changes else node


def scope_statement(statement: Statement, active: tuple[str, ...]) -> Statement:
    """A statement with the active notations recorded on its quotations.

    Parameters
    ----------
    statement : Statement
        A statement of a module or of a module body.
    active : tuple[str, ...]
        The flat names of the notations active where it stands.

    Returns
    -------
    Statement
        The statement, each quotation (value or pattern) naming ``active``.
    """
    result = _scope_quotations(statement, active)
    assert isinstance(result, Statement)
    return result


def scope_test(test: TestDecl, active: tuple[str, ...]) -> TestDecl:
    """A test with the active notations recorded on its quotations.

    Parameters
    ----------
    test : TestDecl
        A ``test``, ``property``, or ``example`` declaration.
    active : tuple[str, ...]
        The flat names of the notations active at the end of its module.

    Returns
    -------
    TestDecl
        The declaration, each quotation naming ``active``.
    """
    result = _scope_quotations(test, active)
    assert isinstance(result, TestDecl)
    return result


def scope_module_notation(
    statements: Sequence[Statement],
    tests: Sequence[TestDecl],
    resolver: ModuleNotations,
) -> tuple[tuple[Statement, ...], tuple[TestDecl, ...]]:
    """Scope one module's notation statements and quotations.

    Parameters
    ----------
    statements : Sequence[Statement]
        The module's walked statements, in order.
    tests : Sequence[TestDecl]
        Its tests, which see the notations active at the end of the module.
    resolver : ModuleNotations
        Resolves the module's notation references.

    Returns
    -------
    tuple[tuple[Statement, ...], tuple[TestDecl, ...]]
        The statements, each ``open notation`` naming its notations, each
        relation naming other notations' productions by flat name, and
        each quotation naming the notations active where it stands; and
        the tests, scoped likewise.
    """
    active: tuple[str, ...] = ()
    scoped: list[Statement] = []
    for statement in statements:
        if isinstance(statement, OpenNotationDecl):
            found = resolver.resolve(statement.target, statement.line, statement.col)
            active = (*active, *(name for name in found if name not in active))
            scoped.append(statement.with_(notations=found))
            continue
        if isinstance(statement, NotationDecl):
            scoped.append(
                statement.with_(
                    relations=tuple(
                        resolver.relation(statement, relation)
                        for relation in statement.relations
                    )
                )
            )
            continue
        scoped.append(scope_statement(statement, active))
    scoped_tests = [scope_test(test, active) for test in tests]
    return tuple(scoped), tuple(scoped_tests)


__all__ = ["NOTATION_KIND", "ModuleNotations", "scope_module_notation"]


def written_name(flat: str, checked: CheckedModule) -> str:
    """How a module writes a name another module declares.

    Parameters
    ----------
    flat : str
        The name in the flat program, ``module.path:name``.
    checked : CheckedModule
        The module that writes it.

    Returns
    -------
    str
        The bare name when the module imports it by name or opens its
        module (and hides nothing of that name); the name qualified by the
        import's alias, or by the module path, otherwise.
    """
    module, local = split_module(flat)
    if module is None:
        return local
    for resolved in checked.imports:
        record = resolved.record
        if record.path != module:
            continue
        if record.items is not None and local in {item.name for item in record.items}:
            return local
        opened = any(
            item.module in (record.path, record.alias)
            and (item.items is None or local in {name.name for name in item.items})
            and local not in {name.name for name in item.hidden}
            for item in checked.names.opens
        )
        if opened:
            return local
        return f"{record.alias or record.path}.{local}"
    return f"{module}.{local}"


def root_spellings(
    statements: Sequence[Statement], checked: CheckedModule
) -> NameSpellingsDecl | None:
    """The root module's spelling of the constructors of imported signatures.

    Parameters
    ----------
    statements : Sequence[Statement]
        The flat program's statements.
    checked : CheckedModule
        The root module.

    Returns
    -------
    NameSpellingsDecl | None
        One spelling per constructor of every signature another module
        declares, or ``None`` when the program has none.
    """
    entries: list[NameSpelling] = []
    for statement in statements:
        if not isinstance(statement, SyntaxDecl):
            continue
        if split_module(statement.name)[0] is None:
            continue
        for constructor in statement.constructors:
            entries.append(
                NameSpelling(
                    flat=constructor.name,
                    written=written_name(constructor.member, checked),
                )
            )
    if not entries:
        return None
    return NameSpellingsDecl(entries=tuple(entries))
