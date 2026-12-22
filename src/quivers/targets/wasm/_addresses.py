"""Retain dynamic QIEC addresses on the existing continuation stack.

A trace frame needs no registers. Relative links include it in a captured
segment, so replay restores the original activation and iteration. When a
request reaches a provider, follow only live links, skipping suspended
segments exactly as the effect dispatcher does.
"""

from __future__ import annotations

LOCALS = "".join(
    f"(local ${x} i32)"
    for x in "calls instances cursor kind site limit saved used bounds addresses".split()
)

# -1 and -2 are already used for clauses and resumption boundaries.
CALL = -3
INSTANCE = -4
LOOP = -5
TRAVERSE = -6
RESTORED = -7
CLAUSE = -8
HISTORY = -9
COMPONENT = -10
BOUNDARY = -11


def frame(kind: int, index: str, name: int | str = 0, *, site: int = 0) -> str:
    """Enter one scope, replacing a completed caller on a tail call."""
    tag = f"(i32.const {name})" if isinstance(name, int) else name
    tail = ""
    if kind == CALL:
        # Retain lexical call sites up to the first repeated callee.
        # Recurrent chains use just the latest activation serial.
        tail = f"""
        (local.set $site (i32.const {site}))
        (if (i32.ne (local.get $sp) (local.get $end)) (then
          (if (i32.eq (i32.load offset=12 (local.get $sp)) (i32.const {CALL})) (then
            (i32.store offset=12 (local.get $sp) (i32.const {HISTORY}))
            (local.set $cursor (local.get $sp))
            (block $endHistory (loop $history
              (br_if $endHistory (i32.eq (local.get $cursor) (local.get $end)))
              (br_if $endHistory (i32.ne (i32.load offset=12 (local.get $cursor)) (i32.const {HISTORY})))
              (if (i32.or (i32.eq (i32.load offset=16 (local.get $cursor)) {tag})
                          (i32.eqz (i32.load offset=20 (local.get $cursor))))
                (then (local.set $site (i32.const 0))))
              (local.set $cursor (i32.add (local.get $cursor) (i32.const 32)))
              (br $history)))
            (if (i32.eqz (local.get $site)) (then (local.set $sp (local.get $cursor))))))))"""
    return f"""
      {tail}
      (if (i32.lt_u (i32.sub (local.get $sp) (local.get $base)) (i32.const 32))
        (then (return (i32.const 7))))
      (local.set $sp (i32.sub (local.get $sp) (i32.const 32)))
      (i32.store (local.get $sp) (i32.const 32))
      (i32.store offset=8 (local.get $sp) (i32.const 0))
      (i32.store offset=12 (local.get $sp) (i32.const {kind}))
      (i32.store offset=16 (local.get $sp) {tag})
      (i32.store offset=20 (local.get $sp) {"(local.get $site)" if kind == CALL else "(i32.const 0)"})
      (i64.store offset=24 (local.get $sp) {index})"""


def next_serial(counter: str) -> str:
    return f"(i64.extend_i32_u (local.tee ${counter} (i32.add (local.get ${counter}) (i32.const 1))))"


def record(capacity: int) -> str:
    """Collect live scopes, then the clause ancestry of the triggering request.

    A clause hides the suspended segment from normal evaluation. Its *ancestry*
    includes other clauses in that segment. A resumption reinstates the path
    outside the clause, so the second walk skips from its boundary to the
    handler's outer continuation. Both walks follow increasing stack offsets.
    """
    k = "(local.get $kind)"
    tag = "(i32.load offset=16 (local.get $cursor))"
    value = "(i64.load offset=24 (local.get $cursor))"
    site = "(i32.load offset=20 (local.get $cursor))"
    link = "(i32.load (local.get $cursor))"

    def emit(label, key):
        return f"""
          (if (i32.ge_u (local.get $used) (i32.const {capacity})) (then (return (i32.const 16))))
          (i64.store (local.get $addresses) (i64.extend_i32_s {label}))
          (i64.store offset=8 (local.get $addresses) {key})
          (local.set $addresses (i32.add (local.get $addresses) (i32.const 16)))
          (local.set $used (i32.add (local.get $used) (i32.const 1)))"""

    def walk(start, end, step, body):
        return f"""
        (local.set $cursor {start})
        (block $scanned (loop $scan
          (br_if $scanned (i32.ge_u (local.get $cursor) {end}))
          (local.set $kind (i32.load offset=12 (local.get $cursor)))
          {body}
          (local.set $cursor (i32.add (local.get $cursor) {step}))
          (br $scan)))"""

    live = f"""
        (if (i32.and (i32.le_s {k} (i32.const {CALL})) (i32.ge_s {k} (i32.const {RESTORED})))
          (then {emit(f"(select {tag} {k} (i32.or (i32.eq {k} (i32.const {CALL})) (i32.eq {k} (i32.const {RESTORED}))))", value)}))"""
    captured = f"""
        (if (i32.or (i32.eq {k} (i32.const {CALL})) (i32.eq {k} (i32.const {HISTORY})))
          (then (if {site}
            (then {emit("(i32.const -2)", f"(i64.extend_i32_u {site})")})
            (else {emit("(i32.const -1)", value)}))))
        (if (i32.eq {k} (i32.const {INSTANCE})) (then {emit(k, value)}))
        (if (i32.and (i32.eq {k} (i32.const {RESTORED})) (i32.lt_s {tag} (i32.const 0)))
          (then {emit(tag, value)}))"""
    # A linear-clause marker lies directly above the clause header. The
    # segment ends at the matching handler, whose frame is not a captured call.
    clauses = f"""
        (if (i32.eq {k} (i32.const {COMPONENT})) (then {emit(tag, value)}))
        (if (i32.eq {k} (i32.const {CLAUSE})) (then
          (local.set $saved (local.get $cursor))
          (local.set $limit (i32.sub
             (i32.add (i32.add (local.get $cursor) (i32.const 32)) (i32.load offset=32 (local.get $cursor)))
             (local.get $frame)))
          {emit("(i32.const 0)", "(i64.const 0)")}
          {walk("(i32.add (local.get $saved) (i32.const 64))", "(local.get $limit)", link, captured)}
          (local.set $cursor (local.get $saved))
          (local.set $kind (i32.const {CLAUSE}))
          {emit("(i32.const -3)", value)}))"""
    step = f"""(select (i32.const 32)
        (select {tag} {link} (i32.eq {k} (i32.const -2))) (i32.eq {k} (i32.const -1)))"""
    return f"""
      {walk("(local.get $sp)", "(local.get $end)", link, live)}
      {walk("(local.get $sp)", "(local.get $end)", step, clauses)}
      (i64.store (local.get $bounds) (i64.extend_i32_u (local.get $used)))
      (local.set $bounds (i32.add (local.get $bounds) (i32.const 8)))"""
