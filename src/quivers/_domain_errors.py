"""The refusal of a distribution's parameter outside its set."""

from __future__ import annotations


class ParameterDomainError(ValueError):
    """A parameter lies outside the set its family's record names.

    Attributes
    ----------
    site : str or None
        The draw or observation whose law the parameter belongs to, once a
        step has named it.
    """

    site: str | None = None

    def __str__(self) -> str:
        """The refusal, led by its site when one is named.

        Returns
        -------
        str
            The message.
        """
        message = super().__str__()
        return message if self.site is None else f"at site {self.site!r}, {message}"


__all__ = ["ParameterDomainError"]
