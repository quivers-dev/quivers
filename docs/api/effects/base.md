# Handler base

Opening an `EffectHandler` as a context manager puts it on the thread-local stack for the
program's `random` or `score` instance [@plotkin2009handlers; @bauer2015programming]. Before a
[sample request](../../guides/inference-foundations.md#trace-and-sample-sites) receives a value,
it passes through the handlers installed for the run. The module defines the stack, run context,
and installation record. The concrete [handlers](handlers.md) implement conditioning,
[tracing](../../tutorials/python/05-variational-inference.md#tracing-the-model), and the other
interpretations.

::: quivers.effects.base
