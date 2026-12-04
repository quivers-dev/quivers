# Theory Engine Refusals

When panproto refuses a request, the [theory engine](engine.md) raises an exception with a typed
payload. A refused composition, for instance, carries a [conflict record](records.md).

::: quivers.gat.errors
    options:
      filters:
        - "!^_"
