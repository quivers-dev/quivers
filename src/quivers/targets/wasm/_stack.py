"""Portable continuation frames for the QIEC evaluator.

The stack grows downward. Each ordinary frame saves a register bank after
a 32-byte header. Offsets 0, 4, 8 and 12 store the relative link, return
block, signed instance (negative for a mask), and handler dispatch table ID.
A clause header instead links over the *entire* suspended segment, keeping
it invisible to requests from the clause. Its last words hold usage bounds
and count. Relative links let a resume copy that segment without relocation.
"""

from __future__ import annotations

from quivers.qiec.effects import ResumptionGrade, ResumptionInterval
from quivers.qiec._tensor_plan import TensorCompileError


def jump(pc: int) -> str:
    return f"(local.set $pc (i32.const {pc})) (br $dispatch)"


def transfer(dst: str, src: str, width: str) -> str:
    return f"(memory.copy {dst} {src} {width})"


def push(
    pc: int, instance: int = 0, handler: int = 0, state: int = 0, *, move=transfer
) -> str:
    return f"""
    (if (i32.lt_u (i32.sub (local.get $sp) (local.get $base)) (local.get $frame))
        (then (return (i32.const 7))))
    (local.set $sp (i32.sub (local.get $sp) (local.get $frame)))
    (i32.store (local.get $sp) (local.get $frame))
    (i32.store offset=4 (local.get $sp) (i32.const {pc}))
    (i32.store offset=8 (local.get $sp) (i32.const {instance}))
    (i32.store offset=12 (local.get $sp) (i32.const {handler}))
    (i32.store offset=28 (local.get $sp) (i32.const {state}))
    {move("(i32.add (local.get $sp) (i32.const 32))", "(local.get $regs)", "(local.get $size)")}
    """


def pop(move=transfer) -> str:
    return f"""
(if (i32.eq (local.get $sp) (local.get $end)) (then (br $done)))
(local.set $pc (i32.load offset=4 (local.get $sp)))
(if (i32.eq (i32.load offset=12 (local.get $sp)) (i32.const -1))
  (then
    (if (i32.lt_u (i32.load offset=24 (local.get $sp)) (i32.load offset=16 (local.get $sp)))
        (then (return (i32.const 9)))))
  (else
    {move("(local.get $regs)", "(i32.add (local.get $sp) (i32.const 32))", "(local.get $size)")}))
(local.set $sp (i32.add (local.get $sp) (i32.load (local.get $sp))))
(br $dispatch)
"""


def capture(
    pc: int, grade: ResumptionGrade | ResumptionInterval, *, move=transfer
) -> str:
    if isinstance(grade, ResumptionInterval):
        lo, hi = grade.minimum, grade.maximum
        if hi > 0xFFFFFFFF:
            raise TensorCompileError("resumption bound exceeds wasm32 counter")
    else:
        lo, hi = {
            ResumptionGrade.ZERO: (0, 0),
            ResumptionGrade.AFFINE: (0, 1),
            ResumptionGrade.LINEAR: (1, 1),
            ResumptionGrade.UNRESTRICTED: (0, 0xFFFFFFFF),
        }[grade]
    return f"""
    (if (i32.lt_u (i32.sub (local.get $sp) (local.get $base)) (i32.const 32))
        (then (return (i32.const 7))))
    (local.set $sp (i32.sub (local.get $sp) (i32.const 32)))
    (i32.store (local.get $sp) (i32.sub (i32.add (local.get $fp) (local.get $frame)) (local.get $sp)))
    (i32.store offset=4 (local.get $sp) (i32.const 0))
    (i32.store offset=8 (local.get $sp) (i32.const 0))
    (i32.store offset=12 (local.get $sp) (i32.const -1))
    (i32.store offset=16 (local.get $sp) (i32.const {lo}))
    (i32.store offset=20 (local.get $sp) (i32.const {hi}))
    (i32.store offset=24 (local.get $sp) (i32.const 0))
    {move("(local.get $regs)", "(i32.add (local.get $fp) (i32.const 32))", "(local.get $size)")}
    {jump(pc)}"""


def perform(instance: int, dispatch: str) -> str:
    return f"""
    (local.set $fp (local.get $sp))
    (local.set $skip (i32.const 0))
    (loop $find
      (if (i32.eq (local.get $fp) (local.get $end)) (then (return (i32.const 8))))
      (if (i32.eq (i32.load offset=8 (local.get $fp)) (i32.const {-instance}))
          (then (local.set $skip (i32.add (local.get $skip) (i32.const 1)))))
      (if (i32.eq (i32.load offset=8 (local.get $fp)) (i32.const {instance}))
        (then (if (local.get $skip)
          (then (local.set $skip (i32.sub (local.get $skip) (i32.const 1))))
          (else {dispatch}))))
      (local.set $fp (i32.add (local.get $fp) (i32.load (local.get $fp))))
      (br $find))"""


def resume(update: str, *, move=transfer) -> str:
    return f"""
    (local.set $fp (local.get $sp))
    (block $found (loop $find
      (if (i32.eq (local.get $fp) (local.get $end)) (then (return (i32.const 9))))
      (br_if $found (i32.eq (i32.load offset=12 (local.get $fp)) (i32.const -1)))
      (local.set $fp (i32.add (local.get $fp) (i32.load (local.get $fp))))
      (br $find)))
    (if (i32.ge_u (i32.load offset=24 (local.get $fp)) (i32.load offset=20 (local.get $fp)))
        (then (return (i32.const 9))))
    (i32.store offset=24 (local.get $fp) (i32.add (i32.load offset=24 (local.get $fp)) (i32.const 1)))
    (local.set $n (i32.sub (i32.load (local.get $fp)) (i32.const 32)))
    (if (i32.lt_u (i32.sub (local.get $sp) (local.get $base)) (local.get $n))
        (then (return (i32.const 7))))
    (local.set $sp (i32.sub (local.get $sp) (local.get $n)))
    {move("(local.get $sp)", "(i32.add (local.get $fp) (i32.const 32))", "(local.get $n)")}
    (local.set $fp (i32.sub (i32.add (local.get $sp) (local.get $n)) (local.get $frame)))
    {update}
    {jump(0)}"""


def _dispatch(blocks: list[str], start: int = 0) -> str:
    """Bound Wasm block nesting for long bodies and avoid a linear scan per jump."""
    if len(blocks) > 32:
        mid = len(blocks) // 2
        return (
            f"(if (i32.lt_u (local.get $pc) (i32.const {start + mid}))"
            f" (then {_dispatch(blocks[:mid], start)})"
            f" (else {_dispatch(blocks[mid:], start + mid)}))"
        )
    labels = [f"$case{i}" for i in range(len(blocks))]
    opens = "".join(f"(block {label} " for label in reversed(labels))
    branches = "".join(f") {code} " for code in blocks)
    index = f"(i32.sub (local.get $pc) (i32.const {start}))"
    return f"(block $invalid {opens}(br_table {' '.join(labels)} $invalid {index}){branches})"


def machine(
    blocks: list[str],
    start: int,
    size: int,
    mail: int,
    work: int,
    depth: int,
    fuel: int,
    init: str,
    commit: str,
) -> str:
    cases = _dispatch(blocks)
    return f"""
    (local.set $regs (local.get $tmp))
    (local.set $size (i32.const {size}))
    (local.set $frame (i32.const {size + 32}))
    (local.set $mail (i32.add (local.get $regs) (local.get $size)))
    (local.set $work (i32.add (local.get $mail) (i32.const {mail})))
    (local.set $base (i32.add (local.get $work) (i32.const {work})))
    (local.set $end (i32.add (local.get $base) (i32.const {depth})))
    (local.set $sp (local.get $end))
    (local.set $fuel (i32.const {fuel}))
    (local.set $pc (i32.const {start}))
    {init}
    (block $done (loop $dispatch
      (if (i32.eqz (local.get $fuel)) (then (return (i32.const 6))))
      (local.set $fuel (i32.sub (local.get $fuel) (i32.const 1)))
      {cases}
      (return (i32.const 8))))
    {commit}"""


LOCALS = "".join(
    f"(local ${name} i32)"
    for name in "regs size frame mail work base end sp fp n skip fuel pc status".split()
)
