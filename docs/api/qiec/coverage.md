# Coverage

An [empty-vector pattern](../../tutorials/qvr/09-indexed-data.md#2-fold-without-a-shape-check) fixes
the length index at zero. For a [GADT](https://en.wikipedia.org/wiki/Generalized_algebraic_data_type)
(generalized algebraic data type) [@xi2003guarded], the coverage checker applies refinements of this
kind to each branch of a case analysis. A constructor whose indices are compatible with the
scrutinee needs a branch, as the
[indexed case rules](../../reference/qvr/types-and-indexed-families.md#indexed-case-analysis) specify.

A case can also give one body for all the constructors its branches do not name. The expansion of such
a default has a branch for each of them.

::: quivers.qiec.coverage

::: quivers.qiec.case_default
