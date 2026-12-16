# Signal processing

The tensor functions behind QVR's [Fourier transforms](../../reference/qvr/fourier-transforms.md)
and [convolution and filtering](../../reference/qvr/convolution-and-filtering.md) builtins. Each
acts along one axis of a batched tensor, agrees with the NumPy or SciPy function of the same name,
and differentiates with respect to every tensor argument. The recursive filters run SciPy's
compiled recursion inside an autograd function whose backward pass is the adjoint recursion.

::: quivers.core.signal
    options:
      filters:
        - "!^_"
        - "!^segmented_fir$"

::: quivers.core.segmented_fir
