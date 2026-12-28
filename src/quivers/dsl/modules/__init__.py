"""Files as modules: imports, qualified names, visibility, and re-exports.

Each ``.qvr`` file is a module whose path follows the directory layout
below a search root, so ``syntax/lambda.qvr`` is ``syntax.lambda``. A
module is a triple of its identity (`ModuleIdentity`), its public
interface (`ModuleInterface`), and its body. Importing includes another
module's interface and keeps the identity of every name it brings in, so a
declaration reached along two import paths is one declaration.

Compilation interprets the module graph statically into one flat program
(`interpret`) before any code generation, so the compiler, the reference
machine, and every transpile target see a single, fully qualified program.

The entry points are `interpret_file`, `interpret_module`, and
`interpret_source`; `quivers.dsl.load` and `quivers.dsl.loads` compile
their result.
"""

from typing import TYPE_CHECKING

from quivers._lazy import lazy_package

if TYPE_CHECKING:
    from quivers.dsl.modules.signature_laws import (
        LawName,
        LawNameRole,
        SignatureLawText,
    )
    from quivers.dsl.modules.errors import (
        ModuleDiagnostic,
        ModuleError,
        ModuleErrorCode,
        SourceLocation,
        module_error,
        near_misses,
    )
    from quivers.dsl.modules.generativity import (
        ALLOCATING_EFFECTS,
        PROGRAM_INSTANCES,
        allocation,
    )
    from quivers.dsl.modules.generic_uses import (
        DeductionRequirement,
        Locate,
        handled_kinds,
        infer_requirements,
        render_slots,
    )
    from quivers.dsl.modules.graph import (
        names_with_constructor_scope,
        LoadedModule,
        ModuleGraph,
        load_graph,
        visible_constructors,
    )
    from quivers.dsl.modules.identity import (
        HOLE_MARK,
        ROOT_MODULE_NAME,
        HoleModule,
        ModuleIdentity,
        SourceModule,
        flat_name,
        module_display,
        parse_module_path,
        source_module,
        AppliedModule,
        ModuleArgument,
        NestedModule,
        ParameterModule,
        SealedModule,
        StatedSignature,
    )
    from quivers.dsl.modules.interface import InterfaceEntry, ModuleInterface
    from quivers.dsl.modules.interpret import (
        FlatProgram,
        SourceMap,
        SourceSpan,
        interpret,
        meta_only_modules,
        name_view,
        refuse_unfilled,
        symbol_flat_name,
        CheckSite,
    )
    from quivers.dsl.modules.linking import (
        HoleDeclaration,
        LinkDeclaration,
        check_well_founded,
        describe_links,
        hole_closure,
        hole_interface,
        hole_of,
        hole_records,
        link_records,
        linked_identity,
        resolve_signature,
        unfilled,
    )
    from quivers.dsl.modules.sites import (
        OwnerTie,
        ShareError,
        SiteAddress,
        SiteError,
        SiteKind,
        SitePattern,
        SiteRecord,
        SiteTable,
        SiteTie,
        SiteTies,
        address_segments,
        site_table,
        site_ties,
    )
    from quivers.dsl.modules.quoted_names import (
        QUOTED_NAME_POSITIONS,
        NameParameter,
        NameParameters,
        NameResolver,
        module_name_resolver,
        resolve_quoted_names,
    )
    from quivers.dsl.modules.loader import (
        ChainLoader,
        FileSystemLoader,
        MODULE_SUFFIX,
        MappingLoader,
        ModuleLoader,
        ModuleSource,
        STANDARD_LIBRARY_NAME,
        STANDARD_LIBRARY_ROOT,
        StandardLibraryLoader,
        MODULE_SUFFIXES,
    )
    from quivers.dsl.modules.parsed import interpret_parsed, needs_interpretation
    from quivers.dsl.modules.sources import (
        load_file_graph,
        interpret_file,
        interpret_module,
        load_source_graph,
        interpret_source,
    )
    from quivers.dsl.modules.resolve import (
        CheckedModule,
        Resolution,
        ResolutionRole,
        ResolvedImport,
        Symbol,
        check_module,
    )

__all__ = [
    "LawName",
    "LawNameRole",
    "SignatureLawText",
    "QUOTED_NAME_POSITIONS",
    "NameParameter",
    "NameParameters",
    "NameResolver",
    "module_name_resolver",
    "resolve_quoted_names",
    "HoleDeclaration",
    "LinkDeclaration",
    "check_well_founded",
    "describe_links",
    "hole_closure",
    "hole_interface",
    "hole_of",
    "hole_records",
    "link_records",
    "linked_identity",
    "resolve_signature",
    "unfilled",
    "OwnerTie",
    "ShareError",
    "SiteAddress",
    "SiteError",
    "SiteKind",
    "SitePattern",
    "SiteRecord",
    "SiteTable",
    "SiteTie",
    "SiteTies",
    "address_segments",
    "site_table",
    "site_ties",
    "ChainLoader",
    "CheckedModule",
    "FileSystemLoader",
    "FlatProgram",
    "HOLE_MARK",
    "HoleModule",
    "InterfaceEntry",
    "LoadedModule",
    "MODULE_SUFFIX",
    "MappingLoader",
    "ModuleDiagnostic",
    "ModuleError",
    "ModuleErrorCode",
    "ModuleGraph",
    "ModuleIdentity",
    "ModuleInterface",
    "ModuleLoader",
    "ModuleSource",
    "STANDARD_LIBRARY_NAME",
    "STANDARD_LIBRARY_ROOT",
    "StandardLibraryLoader",
    "ROOT_MODULE_NAME",
    "Resolution",
    "ResolutionRole",
    "ResolvedImport",
    "SourceLocation",
    "SourceMap",
    "SourceModule",
    "SourceSpan",
    "Symbol",
    "check_module",
    "flat_name",
    "interpret",
    "meta_only_modules",
    "interpret_file",
    "interpret_module",
    "interpret_parsed",
    "needs_interpretation",
    "refuse_unfilled",
    "interpret_source",
    "load_file_graph",
    "load_source_graph",
    "load_graph",
    "module_display",
    "name_view",
    "module_error",
    "near_misses",
    "parse_module_path",
    "source_module",
    "symbol_flat_name",
    "visible_constructors",
    "names_with_constructor_scope",
    "CheckSite",
    "MODULE_SUFFIXES",
    "AppliedModule",
    "ModuleArgument",
    "NestedModule",
    "ParameterModule",
    "SealedModule",
    "StatedSignature",
    "ALLOCATING_EFFECTS",
    "PROGRAM_INSTANCES",
    "allocation",
    "DeductionRequirement",
    "Locate",
    "handled_kinds",
    "infer_requirements",
    "render_slots",
]

if TYPE_CHECKING:
    from quivers.dsl.modules.interface import (
        WithheldName,
    )

__all__ += [
    "WithheldName",
]


__getattr__, __dir__ = lazy_package(__name__)
