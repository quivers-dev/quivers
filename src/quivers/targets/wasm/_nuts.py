"""Emit the multinomial tree reduction of inference.mcmc.hmc.NUTSKernel.

A depth-d doubling visits 2**d leaves. The set bits of the leaf count
identify completed left subtrees. A carry merges siblings, testing the
two endpoints for a turn. Only one pending sibling per level survives.
"""

from __future__ import annotations

from math import prod
from quivers.qiec._tensor_plan import Element, _Expr
from quivers.inference.mcmc.adapt import DualAveraging, _covariance_weights
from quivers.inference.mcmc.hmc import NUTSKernel, _STEP_SIZE_INIT_LOG_ACCEPT
from ._runtime import addr, copy
from . import _dense
from ._layout import aligned
from ._kernels import loop
from ._inference import element, real, gaussian, leapfrog, uniform


LOCALS = _dense.LOCALS + "".join(
    f"(local ${name} {kind})"
    for kind, names in (
        (
            "i32",
            "budget depth leaves count level node backward divergent iter start growing",
        ),
        (
            "f64",
            "initial signed rate probability success left right distance proposal weight joint hbar mu m avg eta",
        ),
    )
    for name in names.split()
)


def outputs(position, steps, mass_matrix):
    fields: tuple[tuple[str, Element], ...] = (
        ("accept_prob", "real"),
        ("tree_depth", "integer"),
        ("diverged", "truth"),
        ("leapfrogs", "integer"),
    )
    for name, kind in fields:
        yield (name,), _Expr("parameter", (steps,), kind=kind)
    yield ("step_size",), _Expr("parameter", ())
    if mass_matrix == "dense":
        n = sum(prod(v.shape) for _, v in position)
        yield ("inverse_mass",), _Expr("parameter", (n, n))
    else:
        for key, x in position:
            yield ("inverse_mass", *key[1:]), x


def _combine(left, right, choose_right):
    """Choose the second proposal with its share of the combined mass."""
    return f"""
    (local.set $total (f64.add (f64.max {left} {right})
      (call $log1p (call $exp (f64.sub (f64.min {left} {right}) (f64.max {left} {right}))))))
    (if (f64.lt {uniform()} (call $exp (f64.sub {right} (local.get $total))))
        (then {choose_right}))"""


def _restart(restore, momentum, joint, step):
    """Reproduce the fresh-momentum bracketing in _HamiltonianKernel._initial_step_size."""
    trial = f"""
      (if (i32.eqz (local.get $budget)) (then (return (i32.const 6))))
      (local.set $budget (i32.sub (local.get $budget) (i32.const 1)))
      {restore}{momentum}{joint}
      (local.set $initial (local.get $joint))
      (local.set $signed (local.get $rate))
      {step}{joint}
      (local.set $delta (f64.sub (local.get $joint) (local.get $initial)))
      (if (f64.ne (local.get $delta) (local.get $delta)) (then (local.set $delta (f64.const -inf))))"""
    cutoff = f"(f64.const {_STEP_SIZE_INIT_LOG_ACCEPT})"
    return f"""
      {trial}
      (local.set $growing (f64.gt (local.get $delta) {cutoff}))
      (block $found (loop $bracket
        {trial}
        (br_if $found (select (f64.le (local.get $delta) {cutoff})
                              (f64.ge (local.get $delta) {cutoff}) (local.get $growing)))
        (local.set $rate (f64.mul (local.get $rate) (select (f64.const 2) (f64.const 0.5) (local.get $growing))))
        (if (i32.or (f64.gt (local.get $rate) (f64.const 1e7)) (f64.eq (local.get $rate) (f64.const 0)))
          (then (return (i32.const 26))))
        (br $bracket)))
      (local.set $mu (call $log (f64.mul (f64.const 10) (local.get $rate))))
      (local.set $avg (f64.const 0))(local.set $hbar (f64.const 0))"""


def _adapt(spec, each, mean, m2, inv, position, restart, dense):
    if not spec.warmup:
        return ""
    config = DualAveraging(1.0, target_accept=spec.target_accept).state_dict()
    n = spec.warmup

    def update(k):
        a = element(mean[k])
        b = element(m2[k])
        x = real(element(position[k]))
        return f"""
        (local.set $distance (f64.sub {x} {real(a)}))
        (f64.store {a} (f64.add {real(a)} (f64.div (local.get $distance) (local.get $m))))
        (f64.store {b} (f64.add {real(b)} (f64.mul (local.get $distance) (f64.sub {x} {real(a)}))))"""

    windows = NUTSKernel(
        adaptation=spec.adaptation, mass_matrix=spec.mass_matrix
    ).adaptation_windows(n)
    metric = ""
    for w in windows:
        if not w.adapts_metric:
            continue
        size = w.stop - w.start
        freeze = ""
        if size >= 2:
            shrink, jitter = _covariance_weights(size)
            freeze = (
                dense.install(size, shrink, jitter)
                if dense
                else each(
                    lambda k: (
                        f"""
              (f64.store {element(inv[k])}
                (f64.add (f64.const {jitter}) (f64.mul (f64.const {shrink}) (f64.div {real(element(m2[k]))} (f64.const {size - 1})))))
              (f64.store {element(m2[k])} (f64.const 0))
              (f64.store {element(mean[k])} (f64.const 0))"""
                    )
                )
            )
        metric += f"""
          (if (i32.lt_u (i32.sub (local.get $iter) (i32.const {w.start})) (i32.const {size}))
            (then
              (local.set $m (f64.convert_i32_u (i32.sub (i32.add (local.get $iter) (i32.const 1)) (i32.const {w.start}))))
              {dense.update() if dense else each(update)}
              (if (i32.eq (local.get $iter) (i32.const {w.stop - 1}))
                (then {freeze} (local.set $start (i32.const {w.stop}))))))"""
    reset = ""
    if restart:
        reset = f"""(if (i32.eq (local.get $start) (i32.add (local.get $iter) (i32.const 1))) (then {restart}))"""
    return f"""
    (local.set $m (f64.convert_i32_u (i32.sub (i32.add (local.get $iter) (i32.const 1)) (local.get $start))))
    (local.set $eta (f64.div (f64.const 1) (f64.add (local.get $m) (f64.const {config["t0"]}))))
    (local.set $hbar (f64.add
      (f64.mul (f64.sub (f64.const 1) (local.get $eta)) (local.get $hbar))
      (f64.mul (local.get $eta) (f64.sub (f64.const {config["target_accept"]}) (local.get $probability)))))
    (local.set $rate (f64.sub (local.get $mu)
      (f64.mul (f64.div (f64.sqrt (local.get $m)) (f64.const {config["gamma"]})) (local.get $hbar))))
    (local.set $eta (call $exp (f64.mul (f64.const {-config["kappa"]}) (call $log (local.get $m)))))
    (local.set $avg (f64.add (f64.mul (local.get $eta) (local.get $rate))
       (f64.mul (f64.sub (f64.const 1) (local.get $eta)) (local.get $avg))))
    (if (i32.eq (local.get $iter) (i32.const {n - 1}))
      (then (local.set $rate (local.get $avg))))
    (local.set $rate (call $exp (local.get $rate)))
    {metric}{reset}"""


def sampler(spec, position, staged, args, aux, grad, each, evaluate, rate, scratch):
    config = NUTSKernel(
        max_tree_depth=spec.max_tree_depth, target_accept=spec.target_accept
    ).configuration()
    sizes = {k: 8 * prod(x.shape) for k, x in position}
    width = sum(sizes.values())
    dense = (
        _dense.Dense(position, staged, scratch) if spec.mass_matrix == "dense" else None
    )
    if dense:
        scratch = dense.end
    inv = {} if dense else {k: staged["inverse_mass", *k[1:]] for k in sizes}

    def vector():
        nonlocal scratch
        start = scratch
        scratch = aligned(start + width)
        return bank("tmp", start)

    def bank(name, start):
        result = {}
        for k, size in sizes.items():
            result[k] = addr(name, start)
            start += size
        return result

    def move(dst, src):
        return "".join(copy(dst[k], src[k], n) for k, n in sizes.items())

    minus, plus, first = ((vector(), vector()) for _ in range(3))
    old, selected, mean, m2 = (vector() for _ in range(4))
    # Each pending subtree stores the near endpoint, a candidate, the
    # candidate's log density and the log weight of the entire subtree.
    stride = 3 * width + 16
    start = scratch
    scratch = aligned(start + stride * spec.max_tree_depth)
    near = bank("node", 0), bank("node", width)
    candidate = bank("node", 2 * width)
    density = addr("node", 3 * width)
    mass = addr("node", 3 * width + 8)
    current = args, aux

    def point(dst, src):
        return move(dst[0], src[0]) + move(dst[1], src[1])

    def metric(k):
        return real(element(inv[k]))

    def velocity(k, bank):
        if dense:
            return dense.velocity(k, bank)
        return f"(f64.mul {metric(k)} {real(element(bank[k]))})"

    # Native recursion still draws once per pending left sibling when
    # unwinding a stopped right subtree. Its candidate is discarded but
    # those draws determine the random stream for the next transition.
    unwind = f"""
        (local.set $level (i32.popcnt (i32.shr_u (local.get $leaves) (local.get $level))))
        (block $done (loop $discard
          (br_if $done (i32.eqz (local.get $level)))
          (drop {uniform()})
          (local.set $level (i32.sub (local.get $level) (i32.const 1)))
          (br $discard)))"""

    def turn(a, b, reverse=False):
        def dot(k):
            def lane(v):
                return real(element(v[k]))

            def project(name, v):
                return f"(local.set ${name} (f64.add (local.get ${name}) (f64.mul (local.get $distance) {velocity(k, v)})))"

            return f"""(local.set $distance (f64.sub {lane(b[0])} {lane(a[0])}))
              {project("left", a[1])}{project("right", b[1])}"""

        sign = "(local.get $backward)" if reverse else "(i32.const 0)"
        return f"""(local.set $left (f64.const 0))(local.set $right (f64.const 0))
        {each(dot)}
        (if (select
          (i32.or (f64.gt (local.get $left) (f64.const 0)) (f64.gt (local.get $right) (f64.const 0)))
          (i32.or (f64.lt (local.get $left) (f64.const 0)) (f64.lt (local.get $right) (f64.const 0))) {sign}) (then {unwind if reverse else ""} (br $stop)))"""

    energy, step = leapfrog(
        each,
        lambda k: element(args[k]),
        lambda k: element(aux[k]),
        grad,
        "(local.get $signed)",
        evaluate,
        lambda k: velocity(k, aux),
    )
    joint = f"""(local.set $kinetic (f64.const 0)){energy}
        (local.set $joint (f64.sub (local.get $score) (f64.mul (f64.const 0.5) (local.get $kinetic))))"""
    momentum = (
        dense.draw(aux)
        if dense
        else each(
            lambda k: (
                f"(f64.store {element(aux[k])} (f64.div {gaussian()} (f64.sqrt {metric(k)})))"
            )
        )
    )
    sibling = _combine(
        real(mass), "(local.get $weight)", "(local.set $accepted (i32.const 1))"
    )
    merge = f"""
        (local.set $level (i32.const 0))
        (local.set $node {addr("tmp", start)})
        (block $merged (loop $carry
          (br_if $merged (i32.eqz (i32.and (local.get $leaves) (i32.shl (i32.const 1) (local.get $level)))))
          (local.set $accepted (i32.const 0))
          {sibling}
          (if (i32.eqz (local.get $accepted)) (then
             {move(selected, candidate)} (local.set $proposal {real(density)})))
          (local.set $weight (local.get $total))
          {point(first, near)}
          (local.set $level (i32.add (local.get $level) (i32.const 1)))
          {turn(first, current, True)}
          (local.set $node {addr("node", stride)})
          (br $carry)))
        {point(near, first)}{move(candidate, selected)}
        (f64.store {density} (local.get $proposal))
        (f64.store {mass} (local.get $weight))"""
    subtree = f"""
      (local.set $leaves (i32.const 0))
      (loop $leaf
        (if (i32.eqz (local.get $budget)) (then (return (i32.const 6))))
        (local.set $budget (i32.sub (local.get $budget) (i32.const 1)))
        {step}{joint}
        (local.set $count (i32.add (local.get $count) (i32.const 1)))
        (local.set $delta (f64.sub (local.get $joint) (local.get $initial)))
        (if (f64.eq (local.get $delta) (local.get $delta)) (then
          (local.set $success (f64.add (local.get $success)
            (call $exp (f64.min (f64.const 0) (local.get $delta)))))))
        (if (i32.eqz (f64.le (f64.abs (local.get $delta)) (f64.const {config["divergence_threshold"]})))
          (then (local.set $divergent (i32.const 1)) (local.set $level (i32.const 0)) {unwind} (br $stop)))
        {point(first, current)}{move(selected, args)}
        (local.set $proposal (local.get $score))
        (local.set $weight (local.get $joint))
        {merge}
        (br_if $leaf (i32.lt_u (local.tee $leaves (i32.add (local.get $leaves) (i32.const 1)))
          (i32.shl (i32.const 1) (i32.sub (local.get $depth) (i32.const 1))))))"""
    choose = _combine(
        "(local.get $peak)",
        "(local.get $weight)",
        move(staged, selected) + "(local.set $previous (local.get $proposal))",
    )
    transition = f"""
      {move(old, staged)}{move(args, staged)}
      {momentum}
      (local.set $score (local.get $previous))
      {joint}
      (local.set $initial (local.get $joint))
      (local.set $peak (local.get $joint))
      {point(minus, current)}{point(plus, current)}
      (local.set $count (i32.const 0))(local.set $depth (i32.const 0))
      (local.set $success (f64.const 0))(local.set $divergent (i32.const 0))
      (block $stop (loop $double
        (local.set $depth (i32.add (local.get $depth) (i32.const 1)))
        (local.set $backward (f64.le {uniform()} (f64.const 0.5)))
        (if (local.get $backward)
          (then {point(current, minus)} (local.set $signed (f64.neg (local.get $rate))))
          (else {point(current, plus)} (local.set $signed (local.get $rate))))
        {evaluate}
        {subtree}
        (if (local.get $backward) (then {point(minus, current)}) (else {point(plus, current)}))
        {choose}
        (local.set $peak (local.get $total))
        {turn(minus, plus)}
        (br_if $double (i32.lt_u (local.get $depth) (i32.const {spec.max_tree_depth})))))
      (local.set $probability (f64.div (local.get $success) (f64.convert_i32_u (local.get $count))))"""
    changed = each(
        lambda k: (
            f"(local.set $accepted (i32.or (local.get $accepted) (f64.ne {real(element(staged[k]))} {real(element(old[k]))})))"
        )
    )
    record = f"""
      (local.set $i (i32.sub (local.get $iter) (i32.const {spec.warmup})))
      (local.set $accepted (i32.const 0)){changed}
      (i32.store8 (i32.add {staged["accepted",]} (local.get $i)) (local.get $accepted))
      (i32.store8 (i32.add {staged["diverged",]} (local.get $i)) (local.get $divergent))
      (i64.store (i32.add {staged["tree_depth",]} (i32.mul (local.get $i) (i32.const 8))) (i64.extend_i32_u (local.get $depth)))
      (i64.store (i32.add {staged["leapfrogs",]} (i32.mul (local.get $i) (i32.const 8))) (i64.extend_i32_u (local.get $count)))
      (f64.store (i32.add {staged["accept_prob",]} (i32.mul (local.get $i) (i32.const 8))) (local.get $probability))"""
    for k, size in sizes.items():
        record += copy(
            f"(i32.add {staged['draws', *k[1:]]} (i32.mul (local.get $i) (i32.const {size})))",
            staged[k],
            size,
        )
    restart = (
        _restart(move(args, staged) + evaluate, momentum, joint, step)
        if spec.adaptation == "windowed"
        else ""
    )
    adapt = _adapt(spec, each, mean, m2, inv, staged, restart, dense)
    body = f"""
    (local.set $budget (i32.const {spec.fuel}))
    (local.set $rate {rate})
    (local.set $mu (call $log (f64.mul (f64.const 10) (local.get $rate))))
    (if (i32.eqz (f64.lt (f64.abs (local.get $previous)) (f64.const inf))) (then (return (i32.const 12))))
    {dense.initialize() if dense else each(lambda k: f"(f64.store {element(inv[k])} (f64.const 1))(f64.store {element(mean[k])} (f64.const 0))(f64.store {element(m2[k])} (f64.const 0))")}
    {restart}
    {loop("iter", spec.steps + spec.warmup, transition + f"(if (i32.lt_u (local.get $iter) (i32.const {spec.warmup})) (then {adapt}) (else {record}))")}
    (f64.store {staged["step_size",]} (local.get $rate))"""
    return body, scratch
