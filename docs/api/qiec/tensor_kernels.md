# Tensor kernels

A tensor kernel is a builtin declared once, as a
[`TensorKernelSpec`][quivers.qiec.tensor_kernels.TensorKernelSpec], whose shape
rule the checker applies, whose batched implementation the reference machine and
the compiled runtime both run, and whose spelling or refusal each transpile target
reads. The registry gathers the catalogues of the
[dense linear-algebra](../../reference/qvr/linear-algebra.md) and
[axis](../../reference/qvr/axes-and-order-statistics.md) builtins.

::: quivers.qiec.tensor_kernels

::: quivers.qiec.kernels
    options:
      members:
        - TENSOR_KERNELS
        - AXIS_FORMS
        - axis_kernel_name
        - label_components
