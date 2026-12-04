# Algebras and Coalgebras

Folding a list with an associative operation and a unit gives one value. Because the operation
is associative, folding nested lists agrees with flattening the lists and folding once. This is
an [algebra of a monad](https://ncatlab.org/nlab/show/algebra+over+a+monad) because it respects
the unit and multiplication [@maclane1998categories]. A coalgebra of a
[comonad](https://ncatlab.org/nlab/show/comonad) dually gives a value structured context. The
[compatibility equations](../../guides/monadic.md#algebras-and-coalgebras) specify these two
interfaces.

::: quivers.monadic.algebras
