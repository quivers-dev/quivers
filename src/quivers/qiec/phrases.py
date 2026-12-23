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

from collections.abc import Callable
import didactic.api as dx

from quivers._values import OPAQUE_BY_VALUE
from quivers.qiec._models import QiecModel
from quivers.qiec.axes import axis_name
from quivers.qiec.types import (
    AxisType,
    IndexTerm,
    TypeExpr,
    as_stored,
    render_axis,
    render_static,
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

    def render(self, spell: Callable[[str], str]) -> str:
        """The name as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name is written.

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

    def render(self, spell: Callable[[str], str]) -> str:
        """The type as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the type is written.

        Returns
        -------
        str
            The rendered type.
        """
        return render_static(self.type, spell)


class AxisMention(QiecModel):
    """What a named axis ranges over, written as `render_axis` writes it.

    Parameters
    ----------
    axis : AxisType
        A finite type or a finite index sort.
    """

    axis: AxisType = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(self, spell: Callable[[str], str]) -> str:
        """The axis as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the axis is written.

        Returns
        -------
        str
            The rendered axis.
        """
        return render_axis(self.axis, spell)


class SizeMention(QiecModel):
    """A size term, written as `render_static` writes it.

    Parameters
    ----------
    size : IndexTerm
        A ``Nat`` size: a literal, a static variable, a size atom of an
        abstract family, or a polynomial in them.
    """

    size: IndexTerm = dx.field(opaque=True, extras=OPAQUE_BY_VALUE)

    def render(self, spell: Callable[[str], str]) -> str:
        """The size as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the size, such as the family of a
            size atom, is written.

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

    def render(self, spell: Callable[[str], str]) -> str:
        """The dimension as the message writes it.

        Parameters
        ----------
        spell : Callable[[str], str]
            How a stored name inside the dimension is written.

        Returns
        -------
        str
            The dimension's label, or its axis or extent rendered.
        """
        return axis_name(self.dimension, spell)


type Mention = (
    NameMention | TypeMention | AxisMention | SizeMention | DimensionMention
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
    """

    texts: tuple[str, ...]
    mentions: tuple[Mention, ...] = dx.field(
        default=(), opaque=True, extras=OPAQUE_BY_VALUE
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
        pieces = [self.texts[0]]
        for mention, text in zip(self.mentions, self.texts[1:], strict=True):
            pieces.append(mention.render(spell))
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
            written.append(stored)
            return stored

        self.render(record)
        return tuple(written)


def phrase(*pieces: str | Mention) -> Phrase:
    """A phrase from its text and its mentions in reading order.

    Adjacent text pieces join, and a mention with no text between it and
    the next is separated by empty text.

    Parameters
    ----------
    *pieces : str | Mention
        The message's literal text and its mentions, in order.

    Returns
    -------
    Phrase
        The phrase.
    """
    texts: list[str] = [""]
    mentions: list[Mention] = []
    for piece in pieces:
        if isinstance(piece, str):
            texts[-1] += piece
        else:
            mentions.append(piece)
            texts.append("")
    return Phrase(texts=tuple(texts), mentions=tuple(mentions))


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
    "Mention",
    "NameMention",
    "Phrase",
    "SizeMention",
    "TypeMention",
    "mention_axis",
    "mention_dimension",
    "mention_name",
    "mention_size",
    "mention_type",
    "phrase",
]
