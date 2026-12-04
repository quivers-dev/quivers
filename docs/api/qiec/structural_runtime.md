# Structural runtime

Checked [encoder, decoder, and loss computations](../../reference/qvr/generated-computations.md#structural-signatures-and-autoencoders)
call registered Python implementations, including when
[differentiating through a run](../../tutorials/qvr/12-structural-autoencoders.md#4-differentiate-through-the-entry-boundary).
Each requested operation needs a runtime provider. An external target can execute a translation
only if it implements those operations.

[`FiniteDecoderSupport`][quivers.qiec.structural_runtime.FiniteDecoderSupport]
checks that each closed term belongs to the chosen object sort of the
decoder's rule presentation. Given a code, `distribution(code)` defines
a finite law on those terms in the presentation's nominal QIEC family.

::: quivers.qiec.structural_runtime
