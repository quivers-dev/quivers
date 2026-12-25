"""A pure, shape-polymorphic residual computation used by both test tiers."""

from __future__ import annotations

from collections.abc import Mapping
import math

import torch
from torch.nn import functional as F


SOURCE = """
define probabilities[a : Nat, b : Nat](z : Real[Fin a,Fin b], keep : Bool[Fin a,Fin b]) : Real[Fin a,Fin b] !{} =
    let lo = amin(z, axis=1)
    let valid = for r : Fin a, c : Fin b. select(keep[r,c], z[r,c], lo[r])
    let hi = amax(valid, axis=1)
    let w = for r : Fin a, c : Fin b. select(keep[r,c],exp(select(keep[r,c],z[r,c],hi[r])-hi[r]),0.0)
    let s = sum(w, axis=1)
    return for r : Fin a, c : Fin b. w[r,c] / select(s[r] > 0.0, s[r], 1.0)

define lookup[t : Nat, d : Nat](a : Real[Fin t,Fin d], b : Real[Fin t,Fin d], c : Real[Fin t,Fin d], m : Bool[Fin t,Fin t]) : Real[Fin t,Fin d] !{} =
    let z = matmul(a,transpose(b)) / sqrt(real(length(a[0])))
    let p <- probabilities[t,t](z,m)
    return matmul(p,c)

define transform[n : Nat, d : Nat, h : Nat, g : Nat, k : Nat, f : Nat](x : Real[Fin n,Fin d], q : Real[Fin h,Fin d,Fin k], key : Real[Fin g,Fin d,Fin k], val : Real[Fin g,Fin d,Fin k], out : Real[Fin h,Fin k,Fin d], ix : Int[Fin h], mask : Bool[Fin n,Fin n], a : Real[Fin d], b : Real[Fin d], up : Real[Fin d,Fin f], down : Real[Fin f,Fin d]) : Real[Fin n,Fin d] !{} =
    let first = rms_norm(x)
    let z = for i : Fin n. first[i] * a
    let queries = matmul(z,q)
    let keys = matmul(z,key)
    let values = matmul(z,val)
    let heads = for j : Fin h. int(j)
    let attended <- traverse(heads,j -> lookup(queries[j],keys[ix[j]],values[ix[j]],mask))
    let combined = sum over j : Fin h. matmul(attended[j],out[j])
    let y = x + combined
    let second = rms_norm(y)
    let u = for i : Fin n. second[i] * b
    let hidden = relu(matmul(u,up))
    return y + matmul(hidden,down)
"""


def case(n: int, d: int, h: int, g: int, k: int, f: int):
    sizes = dict(n=n, d=d, h=h, g=g, k=k, f=f)
    assignments = tuple(f"{name}={v}" for name, v in sizes.items())
    generator = torch.Generator().manual_seed(813)

    def real(*dims):
        return torch.randn(*dims, dtype=torch.float64, generator=generator) / math.sqrt(
            d
        )

    data = dict(
        x=real(n, d),
        q=real(h, d, k),
        key=real(g, d, k),
        val=real(g, d, k),
        out=real(h, k, d),
        ix=torch.arange(h) % g,
        mask=torch.ones(n, n, dtype=torch.bool).tril(),
        a=real(d),
        b=real(d),
        up=real(d, f),
        down=real(f, d),
    )
    return assignments, data


def reference(t: Mapping[str, torch.Tensor]) -> torch.Tensor:
    x = t["x"]
    width = x.shape[-1:]
    z = F.rms_norm(x, width, t["a"], 1e-6)
    q = z @ t["q"]
    k = (z @ t["key"]).index_select(0, t["ix"])
    v = (z @ t["val"]).index_select(0, t["ix"])
    heads = F.scaled_dot_product_attention(q, k, v, attn_mask=t["mask"])
    y = x + (heads @ t["out"]).sum(0)
    return y + torch.relu(F.rms_norm(y, width, t["b"], 1e-6) @ t["up"]) @ t["down"]
