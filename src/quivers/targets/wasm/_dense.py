"""Dense positive-definite metrics in the order of a position frame."""

from math import prod
from ._kernels import loop, stride
from ._layout import aligned
from ._runtime import addr
from ._inference import gaussian, real

R = "(local.get $mr)"
C = "(local.get $mc)"
T = "(local.get $mt)"
SUM = "(local.get $msum)"
LOCALS = "(local $mr i32)(local $mc i32)(local $mt i32)(local $msum f64)"


def at(ptr, i):
    return f"(i32.add {ptr} {stride(i, 8)})"


def prefix(limit, body):
    return f"""(local.set $mt (i32.const 0))
      (block $finished (loop $dot
        (br_if $finished (i32.ge_u {T} {limit}))
        {body}
        (local.set $mt (i32.add {T} (i32.const 1)))
        (br $dot)))"""


class Dense:
    """Keep the metric, its triangular factor and its online estimator disjoint."""

    def __init__(self, position, staged, scratch):
        self.first = position[0][0]
        self.x = staged[self.first]
        self.offsets = {}
        self.n = 0
        for key, v in position:
            self.offsets[key] = self.n
            self.n += prod(v.shape)
        n = self.n
        self.inv = staged["inverse_mass",]
        self.chol = addr("tmp", scratch)
        self.cov = addr("tmp", scratch + 8 * n * n)
        self.mean = addr("tmp", scratch + 16 * n * n)
        self.delta = addr("tmp", scratch + 16 * n * n + 8 * n)
        self.end = aligned(scratch + 16 * n * n + 16 * n)

    def cell(self, base, i=R, j=C):
        return at(base, stride(i, self.n, j))

    def reset(self):
        return f"""(memory.fill {self.cov} (i32.const 0) (i32.const {8 * self.n * (self.n + 1)}))"""

    def initialize(self):
        identity = f"""(local.set $msum (f64.convert_i32_u (i32.eq {R} {C})))
          (f64.store {self.cell(self.inv)} {SUM})
          (f64.store {self.cell(self.chol)} {SUM})"""
        return self.reset() + loop("mr", self.n, loop("mc", self.n, identity))

    def update(self):
        # Position leaves are the contiguous prefix of the retained state.
        delta = at(self.delta, R)
        mean = at(self.mean, R)
        m2 = self.cell(self.cov)
        first = f"""(f64.store {delta} (f64.sub {real(at(self.x, R))} {real(mean)}))
          (f64.store {mean} (f64.add {real(mean)} (f64.div {real(delta)} (local.get $m))))"""
        second = f"""(f64.store {m2} (f64.add {real(m2)}
            (f64.mul {real(delta)} (f64.sub {real(at(self.x, C))} {real(at(self.mean, C))}))))"""
        return loop("mr", self.n, first) + loop(
            "mr", self.n, loop("mc", self.n, second)
        )

    def install(self, size, shrink, jitter):
        # Match WelfordCovariance.covariance and _MassMatrix.set_inverse.
        lower = self.cell(self.chol)
        dot = f"""(local.set $msum (f64.sub {SUM}
          (f64.mul {real(self.cell(self.chol, R, T))} {real(self.cell(self.chol, C, T))})))"""
        body = f"""(local.set $msum (f64.mul (f64.const {shrink})
          (f64.div (f64.mul (f64.const 0.5)
             (f64.add {real(self.cell(self.cov))} {real(self.cell(self.cov, C, R))}))
            (f64.const {size - 1}))))
          (if (i32.eq {R} {C}) (then (local.set $msum
            (f64.add (f64.add {SUM} (f64.const {jitter})) (f64.const 1e-8)))))
          (f64.store {self.cell(self.inv)} {SUM})
          (if (i32.le_u {C} {R}) (then
            {prefix(C, dot)}
            (if (i32.eq {R} {C})
              (then (if (i32.eqz (i32.and (f64.gt {SUM} (f64.const 0)) (f64.lt {SUM} (f64.const inf))))
                (then (return (i32.const 27))))
                (f64.store {lower} (f64.sqrt {SUM})))
              (else (f64.store {lower} (f64.div {SUM} {real(self.cell(self.chol, C, C))}))))))"""
        return loop("mr", self.n, loop("mc", self.n, body)) + self.reset()

    def draw(self, bank):
        # Solve L^T p = epsilon from the last coordinate to the first.
        base = bank[self.first]
        dot = f"""(local.set $msum (f64.sub {SUM}
          (f64.mul {real(self.cell(self.chol, T, R))} {real(at(base, T))})))"""
        back = f"""(local.set $mr (i32.sub (i32.const {self.n - 1}) {C}))
          (local.set $msum {real(at(base, R))})
          {prefix(f"(i32.const {self.n})", f"(if (i32.gt_u {T} {R}) (then {dot}))")}
          (f64.store {at(base, R)} (f64.div {SUM} {real(self.cell(self.chol, R, R))}))"""
        return loop("mr", self.n, f"(f64.store {at(base, R)} {gaussian()})") + loop(
            "mc", self.n, back
        )

    def velocity(self, key, bank):
        row = f"(i32.add (local.get $j) (i32.const {self.offsets[key]}))"
        dot = f"""(local.set $msum (f64.add {SUM}
          (f64.mul {real(self.cell(self.inv, row, T))} {real(at(bank[self.first], T))})))"""
        return f"""(block (result f64) (local.set $msum (f64.const 0))
             {loop("mt", self.n, dot)} {SUM})"""
