"""quivers.dsl.compiler: AST -> Program compiler.

Re-exports the public surface from the package's submodules.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.compiler.core import Compiler
    from quivers.dsl.compiler._prelude import CompileError

__all__ = ["CompileError", "Compiler"]

__getattr__, __dir__ = lazy_package(__name__)
