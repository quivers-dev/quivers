# Content hashes

Renaming bound variables preserves a declaration's hash. Checked declarations and subterms are
serialized canonically, and their identities use a shared digest computed modulo
[alpha-equivalence](https://ncatlab.org/nlab/show/alpha-equivalence).
[Content identity](../../semantics/content-identity.md) specifies what enters the hash.

::: quivers.qiec.content_hash
