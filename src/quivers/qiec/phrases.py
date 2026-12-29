"""Diagnostic messages that keep the names and types they mention.

A refusal names items and types: an expected and an actual type, a
constructor, an axis. A message baked into text fixes how each is spelled
where the refusal is raised, but only the layer that reports it knows how
the user writes a name: an item a module generates for an abstraction is
stored under a name no source can write. A `Phrase` keeps the text
between its mentions and the mentions themselves, so the reporter renders
it with its own spelling, and tooling reads the names it mentions without
parsing the text.
"""

from collections.abc import Callable, Iterable, Mapping
import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.effects import (
    EffectRow,
    RowEntry,
    render_row_entry,
    render_instance,
    render_named_static,
    render_row,
    row_tails,
)
from quivers.qiec.identifiers import EffectInstanceId, RowVariableId
from quivers.qiec.kinds import Telescope
from quivers.qiec.types import (
    axis_name,
    AxisType,
    IndexTerm,
    StaticArgument,
    TypeExpr,
    as_stored,
    render_axis,
    render_static,
    render_telescope,
)


class NameMention(QiecModel):
    """A stored name of an item, a constructor, or a family.

    Parameters
    ----------
    name : str
        The name as it is stored.
    quoted : bool
        Whether the message writes the name as a quoted string literal.
    """

    name: str
    quoted: bool = False

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The name as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance; none occurs
            here.

        Returns
        -------
        str
            The spelled name, quoted as `repr` quotes a string when
            ``quoted`` holds.
        """
        written = spell(self.name)
        return repr(written) if self.quoted else written


class TypeMention(QiecModel):
    """A type, written as `render_static` writes it.

    Parameters
    ----------
    type : TypeExpr
        The type.
    """

    type: TypeExpr = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The type as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the type is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance, for the row of an
            arrow in it.

        Returns
        -------
        str
            The rendered type.
        """
        return render_named_static(self.type, names, spell)


class AxisMention(QiecModel):
    """What a named axis ranges over, written as `render_axis` writes it.

    Parameters
    ----------
    axis : AxisType
        A finite type or a finite index sort.
    """

    axis: AxisType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The axis as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the axis is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance; none occurs
            here.

        Returns
        -------
        str
            The rendered axis.
        """
        return render_axis(self.axis, spell)


class StaticMention(QiecModel):
    """A static term, written as `render_static` writes it.

    Parameters
    ----------
    term : StaticArgument
        A type, an index or size, or an effect term.
    blank_unsolved : bool
        Whether an unsolved metavariable, whose stored name begins with
        ``?``, is written ``_``: a term elaborated only in part names no
        variable the source wrote.
    """

    term: StaticArgument = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    blank_unsolved: bool = False

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The term as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the term is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance, for the row of an
            arrow in it.

        Returns
        -------
        str
            The rendered term.
        """
        if not self.blank_unsolved:
            return render_named_static(self.term, names, spell)
        return render_named_static(
            self.term,
            names,
            lambda name: "_" if name.startswith("?") else spell(name),
        )


class SizeMention(QiecModel):
    """A size term, written as `render_static` writes it.

    Parameters
    ----------
    size : IndexTerm
        A ``Nat`` size: a literal, a static variable, a size atom of an
        abstract family, or a polynomial in them.
    """

    size: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The size as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the size, such as the family of a
            size atom, is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance; none occurs
            here.

        Returns
        -------
        str
            The rendered size.
        """
        return render_static(self.size, spell)


class DimensionMention(QiecModel):
    """A tensor dimension, written as `axis_name` writes it.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.
    """

    dimension: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The dimension as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the dimension is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance; none occurs
            here.

        Returns
        -------
        str
            The dimension's label, or its axis or extent rendered.
        """
        return axis_name(self.dimension, spell)


class RowMention(QiecModel):
    """An effect row, written as `render_row` writes it.

    Parameters
    ----------
    row : EffectRow
        The row.
    instances : tuple[tuple[EffectInstanceId, str], ...]
        The stored name of each named instance the row mentions, among its
        entries or the instances its tail lacks.
    tails : tuple[tuple[RowVariableId, str], ...]
        The spelling of each row variable, when it differs from its name
        (`row_tails`).
    """

    row: EffectRow = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    instances: tuple[tuple[EffectInstanceId, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    tails: tuple[tuple[RowVariableId, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The row as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written: each instance's name and each
            name inside an entry's effect.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance, for those the
            mention gives no name.

        Returns
        -------
        str
            The rendered row.
        """
        return render_row(
            self.row,
            {**(names or {}), **dict(self.instances)},
            dict(self.tails),
            spell,
        )


class EntryMention(QiecModel):
    """One effect instance, written as `render_row_entry` or `render_instance` does.

    Parameters
    ----------
    entry : RowEntry
        The instance and its interface.
    interface : bool
        Whether the message writes the interface after the instance's name.
    """

    entry: RowEntry = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)
    interface: bool = True

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The instance as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance.

        Returns
        -------
        str
            The rendered instance, its interface alone when it has no name.
        """
        if self.interface:
            return render_row_entry(self.entry, names, spell)
        return render_instance(self.entry.instance, self.entry.effect, names, spell)


class TelescopeMention(QiecModel):
    """A static telescope, written as `render_telescope` writes it.

    Parameters
    ----------
    telescope : Telescope
        The binders, in order.
    """

    telescope: Telescope = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(
        self,
        spell: Callable[[str], str],
        names: Mapping[EffectInstanceId, str] | None = None,
    ) -> str:
        """The telescope as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How the stored name of a declared sort is written.
        names : Mapping[EffectInstanceId, str] | None
            The source name of each lexical instance; none occurs
            here.

        Returns
        -------
        str
            The rendered binder list, ``[]`` for no binders.
        """
        return render_telescope(self.telescope, spell) or "[]"


type Mention = (
    NameMention
    | TypeMention
    | StaticMention
    | AxisMention
    | SizeMention
    | DimensionMention
    | RowMention
    | EntryMention
    | TelescopeMention
)
"""A name or a type a diagnostic message mentions."""


class Phrase(QiecModel):
    """A diagnostic message as text around the names and types it mentions.

    Parameters
    ----------
    texts : tuple[str, ...]
        The literal text before, between, and after the mentions: one more
        piece than there are mentions.
    mentions : tuple[Mention, ...]
        The names and types the message mentions, in order.
    instances : tuple[tuple[EffectInstanceId, str], ...]
        The stored name of each effect instance source names, for the rows
        the mentions contain (`naming`).
    """

    texts: tuple[str, ...]
    mentions: tuple[Mention, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )
    instances: tuple[tuple[EffectInstanceId, str], ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
    )

    def naming(self, names: Mapping[EffectInstanceId, str]) -> "Phrase":
        """This phrase with the source names of effect instances.

        Parameters
        ----------
        names : Mapping[EffectInstanceId, str]
            The stored name of each lexical instance, such as a registry's
            ``instance_names``.

        Returns
        -------
        Phrase
            The phrase, whose rows name those instances wherever they occur,
            the row of a function type included.
        """
        return Phrase(
            texts=self.texts,
            mentions=self.mentions,
            instances=tuple({**dict(self.instances), **names}.items()),
        )

    def render(self, spell: Callable[[str], str] = as_stored) -> str:
        """The message with each mention written by a spelling.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written; the name as stored by default,
            which gives the text the raising site would have written.

        Returns
        -------
        str
            The message.

        Raises
        ------
        ValueError
            If there is not exactly one more text piece than mentions.
        """
        if len(self.texts) != len(self.mentions) + 1:
            raise ValueError(
                f"a phrase has one more text piece than mentions; got "
                f"{len(self.texts)} pieces and {len(self.mentions)} mentions"
            )
        names = dict(self.instances)
        pieces = [self.texts[0]]
        for mention, text in zip(self.mentions, self.texts[1:], strict=True):
            pieces.append(mention.render(spell, names))
            pieces.append(text)
        return "".join(pieces)

    @property
    def names(self) -> tuple[str, ...]:
        """Every stored name the message writes, in order.

        Returns
        -------
        tuple[str, ...]
            The names of the name mentions and the names inside the type
            mentions, each as it is stored.
        """
        written: list[str] = []

        def record(stored: str) -> str:
            """Note a stored name and write it unchanged.

            Parameters
            ----------
            stored : str
                The name as it is stored.

            Returns
            -------
            str
                The same name.
            """
            written.append(stored)
            return stored

        self.render(record)
        return tuple(written)


def phrase(*pieces: str | Mention | Phrase) -> Phrase:
    """A phrase from its text and its mentions in reading order.

    Adjacent text pieces join, a mention with no text between it and the
    next is separated by empty text, and a phrase among the pieces is
    spliced in with its own text and mentions.

    Parameters
    ----------
    *pieces : str | Mention | Phrase
        The message's literal text, its mentions, and phrases it quotes,
        in order.

    Returns
    -------
    Phrase
        The phrase.
    """
    texts: list[str] = [""]
    mentions: list[Mention] = []
    instances: dict[EffectInstanceId, str] = {}
    for piece in pieces:
        if isinstance(piece, Phrase):
            instances.update(piece.instances)
            texts[-1] += piece.texts[0]
            for mention, text in zip(piece.mentions, piece.texts[1:], strict=True):
                mentions.append(mention)
                texts.append(text)
        elif isinstance(piece, str):
            texts[-1] += piece
        else:
            mentions.append(piece)
            texts.append("")
    return Phrase(
        texts=tuple(texts),
        mentions=tuple(mentions),
        instances=tuple(instances.items()),
    )


def mention_name(stored: str, *, quoted: bool = False) -> NameMention:
    """A mention of a stored name.

    Parameters
    ----------
    stored : str
        The name as it is stored.
    quoted : bool
        Whether the message writes it as a quoted string literal.

    Returns
    -------
    NameMention
        The mention.
    """
    return NameMention(name=stored, quoted=quoted)


def mention_axis(axis: AxisType) -> AxisMention:
    """A mention of what a named axis ranges over.

    Parameters
    ----------
    axis : AxisType
        A finite type or a finite index sort.

    Returns
    -------
    AxisMention
        The mention.
    """
    return AxisMention(axis=axis)


def mention_size(size: IndexTerm) -> SizeMention:
    """A mention of a size term.

    Parameters
    ----------
    size : IndexTerm
        A ``Nat`` size.

    Returns
    -------
    SizeMention
        The mention.
    """
    return SizeMention(size=size)


def mention_dimension(dimension: IndexTerm) -> DimensionMention:
    """A mention of a tensor dimension.

    Parameters
    ----------
    dimension : IndexTerm
        A tensor dimension.

    Returns
    -------
    DimensionMention
        The mention.
    """
    return DimensionMention(dimension=dimension)


def mention_static(
    term: StaticArgument, *, blank_unsolved: bool = False
) -> StaticMention:
    """A mention of a static term: a type, a size, or an effect term.

    Parameters
    ----------
    term : StaticArgument
        The term.
    blank_unsolved : bool
        Whether an unsolved metavariable is written ``_``.

    Returns
    -------
    StaticMention
        The mention.
    """
    return StaticMention(term=term, blank_unsolved=blank_unsolved)


def joined(mentions: Iterable[Mention], separator: str) -> tuple[str | Mention, ...]:
    """The pieces of a phrase naming several mentions, with text between them.

    Parameters
    ----------
    mentions : Iterable[Mention]
        The mentions, in the order the message names them.
    separator : str
        The text between two consecutive mentions.

    Returns
    -------
    tuple[str | Mention, ...]
        The mentions with the separator between each two, to be spread
        into `phrase`.
    """
    pieces: list[str | Mention] = []
    for mention in mentions:
        if pieces:
            pieces.append(separator)
        pieces.append(mention)
    return tuple(pieces)


def mention_row(
    row: EffectRow,
    names: Mapping[EffectInstanceId, str],
    tails: Mapping[RowVariableId, str] | None = None,
) -> RowMention:
    """A mention of an effect row.

    Parameters
    ----------
    row : EffectRow
        The row.
    names : Mapping[EffectInstanceId, str]
        The stored name of each lexical instance, such as a registry's
        ``instance_names``; the mention keeps those the row names.
    tails : Mapping[RowVariableId, str] | None
        The spelling of each row variable, when it differs from its name.

    Returns
    -------
    RowMention
        The mention.
    """
    mentioned = (
        *(entry.instance for entry in row.entries),
        *(row.tail.lacks if row.tail is not None else ()),
    )
    return RowMention(
        row=row,
        instances=tuple(
            (identity, names[identity]) for identity in mentioned if identity in names
        ),
        tails=tuple((tails or {}).items()),
    )


def mention_rows(
    rows: tuple[EffectRow, ...], names: Mapping[EffectInstanceId, str]
) -> tuple[RowMention, ...]:
    """Mentions of several rows whose distinct row variables read apart.

    Parameters
    ----------
    rows : tuple[EffectRow, ...]
        The rows one message mentions.
    names : Mapping[EffectInstanceId, str]
        The stored name of each lexical instance.

    Returns
    -------
    tuple[RowMention, ...]
        The mention of each row, in order (`row_tails`).
    """
    tails = row_tails(rows)
    return tuple(mention_row(row, names, tails) for row in rows)


def mention_entry(entry: RowEntry, *, interface: bool = True) -> EntryMention:
    """A mention of one effect instance.

    Parameters
    ----------
    entry : RowEntry
        The instance and its interface.
    interface : bool
        Whether the message writes the interface after the instance's name.

    Returns
    -------
    EntryMention
        The mention, whose name `Phrase.naming` supplies.
    """
    return EntryMention(entry=entry, interface=interface)


def mention_telescope(telescope: Telescope) -> TelescopeMention:
    """A mention of a static telescope.

    Parameters
    ----------
    telescope : Telescope
        The binders, in order.

    Returns
    -------
    TelescopeMention
        The mention.
    """
    return TelescopeMention(telescope=telescope)


def mention_type(written: TypeExpr) -> TypeMention:
    """A mention of a type.

    Parameters
    ----------
    written : TypeExpr
        The type.

    Returns
    -------
    TypeMention
        The mention.
    """
    return TypeMention(type=written)


__all__ = [
    "AxisMention",
    "DimensionMention",
    "EntryMention",
    "Mention",
    "NameMention",
    "Phrase",
    "RowMention",
    "SizeMention",
    "StaticMention",
    "TelescopeMention",
    "TypeMention",
    "mention_axis",
    "mention_dimension",
    "mention_name",
    "mention_entry",
    "mention_row",
    "mention_rows",
    "mention_size",
    "mention_static",
    "mention_telescope",
    "mention_type",
    "phrase",
]
