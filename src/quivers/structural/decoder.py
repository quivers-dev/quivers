"""Decoder runtime: Markov kernels from code vectors to terms.

A `Decoder` is a Markov kernel ``R^D -> T_Σ`` from code vectors to the
terms of a signature Σ, that is, a morphism ``R^D -> T_Σ`` of the Kleisli
category of the distribution monad. It is a ``torch.nn.Module`` exposing
two operations:

* `sample`: draws a single `Term` from the
  distribution induced by an input vector.
* `log_prob`: scores an observed term under the same
  distribution.

The corecursion structure over a signature Σ is:

1. At each sort position, the decoder produces logits over its
   *choice set*: every constructor whose codomain is
   that sort, plus the built-in `BOUND_VAR_OP` whenever the
   context Γ contains at least one in-scope variable of that sort.
2. For the chosen op, the parent vector is split into per-child
   sub-vectors by the per-(sort, arity) ``factor`` function, and
   the decoder recurses on each child under the same canonical
   form used by the encoder.
3. Data-sorted children are sampled from a closed vocabulary via
   the per-sort ``primitive`` head; index-sorted children are
   sampled via `binder_select` over the in-scope variables.
4. An argument that binds variables extends Γ by them before the
   decoder recurses on it, exactly mirroring the encoder.

Termination is depth-bounded at construction. At the budget limit
the choice set is restricted to recursion-terminating ops (every
child sort is data / index, never object); if no such op exists at
a sort, the decoder raises.

No silent type coercion or sentinel value is ever emitted: an
observed term whose shape doesn't match the canonical form raises.
"""

from __future__ import annotations

from collections.abc import Callable
from graphlib import TopologicalSorter
from itertools import product

import torch
import torch.nn as nn

from .encoder import BOUND_VAR_OP
from .signature import (
    BoundVariable,
    Context,
    DataLeaf,
    EMPTY_CONTEXT,
    Signature,
    Term,
    TermArg,
    bound_var,
    variable_of,
)


def _categorical(logits: torch.Tensor) -> torch.distributions.Categorical:
    return torch.distributions.Categorical(logits=logits)


class Decoder(nn.Module):
    """A Kleisli coalgebraic decoder over a signature.

    Parameters
    ----------
    name : str
        Identifier used in diagnostics.
    signature : Signature
        The Σ whose terms this decoder generates.
    sort_dims : dict[str, int]
        Per-sort embedding dimension.
    depth : int
        Hard upper bound on recursion depth. Sampling beyond this
        depth is restricted to recursion-terminating ops at each
        sort.
    structure_fns : dict[str, callable]
        Per-sort logit producers ``(vec) -> Tensor``. Indexed by
        sort name, plus a shared ``"*"`` entry consulted when no
        sort-specific entry exists.
    primitive_fns : dict[str, callable]
        Per-data-sort logit producers over the closed token vocab.
    factor_fns : dict[str, dict[int, callable]]
        Per-sort, per-arity child-vector projections
        ``(parent_vec) -> tuple[Tensor, …]`` of ``n`` sub-vectors.
    binder_select_fn : callable
        ``(parent_vec, list_of_var_embeddings) -> Tensor`` of
        logits over the in-scope variables of a sort, used by
        `BOUND_VAR_OP` and by index-sorted child positions.
    data_vocab : dict[str, list]
        Per-data-sort closed vocabulary aligned with the column
        order of the corresponding ``primitive_fns`` output.
    modules_owned : list[nn.Module] or None
        Modules holding the parameters of the logit producers and
        projections, registered as submodules so their parameters
        train.

    Raises
    ------
    ValueError
        If ``depth`` is not positive, or if a constructor of the signature
        takes a constant, whose values have no embedding
        (`Signature.neural_refusal`).
    """

    def __init__(
        self,
        name: str,
        signature: Signature,
        sort_dims: dict[str, int],
        depth: int,
        structure_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]],
        primitive_fns: dict[str, Callable[[torch.Tensor], torch.Tensor]],
        factor_fns: dict[
            str, dict[int, Callable[[torch.Tensor], tuple[torch.Tensor, ...]]]
        ],
        binder_select_fn: Callable[[torch.Tensor, list[torch.Tensor]], torch.Tensor],
        data_vocab: dict[str, list[DataLeaf]],
        modules_owned: list[nn.Module] | None = None,
    ) -> None:
        refusal = signature.neural_refusal("decoder")
        if refusal is not None:
            raise ValueError(f"decoder {name!r}: {refusal}")
        super().__init__()
        self.name = name
        self.signature = signature
        self.sort_dims = dict(sort_dims)
        if depth <= 0:
            raise ValueError(f"decoder {name!r}: depth must be positive, got {depth}")
        self.depth = depth
        self.structure_fns = dict(structure_fns)
        self.primitive_fns = dict(primitive_fns)
        self.factor_fns = {s: dict(fs) for s, fs in factor_fns.items()}
        self.binder_select_fn = binder_select_fn
        self.data_vocab = dict(data_vocab)
        self._candidates_by_sort = self._collect_candidates()
        # The closed terms of a bounded decoder's complete support and its
        # bound, set by `bound_support`; a decoder law draws among them.
        self.support_terms: tuple[Term, ...] | None = None
        self.support_limit: int | None = None
        for i, m in enumerate(modules_owned or []):
            self.add_module(f"_dec_{i}", m)

    def _collect_candidates(self) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for name, c in self.signature.constructors.items():
            out.setdefault(c.codomain, []).append(name)
        return out

    # -----------------------------------------------------------------
    # Sampling
    # -----------------------------------------------------------------

    def sample(
        self,
        vec: torch.Tensor,
        ctx: Context | None = None,
        sort: str | None = None,
    ) -> Term:
        """Draw one term from the decoder's distribution.

        Parameters
        ----------
        vec : torch.Tensor
            The embedding to decode from.
        ctx : Context or None
            The scope of in-scope bound variables; `EMPTY_CONTEXT`
            when omitted.
        sort : str or None
            The sort of the term to draw; the first declared object
            sort when omitted.

        Returns
        -------
        Term
            The sampled term.

        Raises
        ------
        RuntimeError
            If no sort is given and the signature has no object sort,
            or the decoder lacks a function, vocabulary, or candidate
            it needs at some position.
        """
        return self._decode_object(
            vec,
            ctx or EMPTY_CONTEXT,
            self._resolve_sort(sort),
            self.depth,
        )

    def __call__(
        self,
        vec: torch.Tensor,
        ctx: Context | None = None,
        sort: str | None = None,
    ) -> Term:  # noqa: D401
        return self.sample(vec, ctx, sort)

    def _resolve_sort(self, sort: str | None) -> str:
        if sort is not None:
            return sort
        sig = self.signature
        # Principal sort: the first declared object sort.
        for s in sig.sorts.values():
            if s.kind == "object":
                return s.name
        raise RuntimeError(
            f"decoder {self.name!r}: signature {sig.name!r} has no object "
            f"sort; specify `sort=…` explicitly"
        )

    # ---- per-sort dispatchers ----

    def _decode_object(
        self,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
        budget: int,
    ) -> Term:
        candidates = self._object_candidates(ctx, sort, budget)
        logits = self._structure_logits(vec, sort, candidates)
        idx = int(_categorical(logits).sample().item())
        choice = candidates[idx]
        if choice == BOUND_VAR_OP:
            return self._decode_bound_var(vec, ctx, sort)
        return self._decode_op(choice, vec, ctx, budget)

    def _decode_data(self, vec: torch.Tensor, sort: str) -> DataLeaf:
        vocab = self.data_vocab.get(sort)
        if not vocab:
            raise RuntimeError(
                f"decoder {self.name!r}: data sort {sort!r} has no vocabulary; "
                f"populate `data_vocab[{sort!r}]` before sampling"
            )
        fn = self.primitive_fns.get(sort) or self.primitive_fns.get("*")
        if fn is None:
            raise RuntimeError(
                f"decoder {self.name!r}: no primitive head for data sort {sort!r}"
            )
        logits = fn(vec)
        if logits.shape[-1] < len(vocab):
            raise RuntimeError(
                f"decoder {self.name!r}: primitive head for {sort!r} produces "
                f"{logits.shape[-1]} logits but the vocabulary has "
                f"{len(vocab)} tokens"
            )
        idx = int(_categorical(logits[..., : len(vocab)]).sample().item())
        return vocab[idx]

    def _decode_index(self, vec: torch.Tensor, ctx: Context, sort: str) -> int:
        in_scope = ctx.by_sort(sort)
        if not in_scope:
            raise RuntimeError(
                f"decoder {self.name!r}: no in-scope variable of sort {sort!r}"
            )
        embeds = [e.embedding for _, e in in_scope]
        logits = self.binder_select_fn(vec, embeds).reshape(-1)
        if logits.shape[0] != len(in_scope):
            raise RuntimeError(
                f"decoder {self.name!r}: binder_select returned "
                f"{logits.shape[0]} logits for {len(in_scope)} in-scope "
                f"variables at sort {sort!r}"
            )
        idx = int(_categorical(logits).sample().item())
        return in_scope[idx][0]

    def _decode_bound_var(
        self,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
    ) -> Term:
        return bound_var(sort, self._decode_index(vec, ctx, sort))

    def _decode_op(
        self,
        op: str,
        vec: torch.Tensor,
        ctx: Context,
        budget: int,
    ) -> Term:
        cons = self.signature.constructors.get(op)
        if cons is None:
            raise RuntimeError(f"decoder {self.name!r}: op {op!r} is not a constructor")
        if cons.arity == 0:
            return Term(op=op, args=())
        sub_vecs = self._factor(vec, op, cons.codomain, cons.arity)
        children: list[TermArg] = []
        for position, child_sort in enumerate(cons.domain):
            inner = self._extend(ctx, cons.bound_at(position), children, list(sub_vecs))
            children.append(
                self._decode_child(sub_vecs[position], inner, child_sort, budget - 1)
            )
        return Term(op=op, args=tuple(children))

    def _extend(
        self,
        ctx: Context,
        scope: tuple[BoundVariable, ...],
        children: list[TermArg],
        vectors: list[torch.Tensor],
    ) -> Context:
        """Extend a context by the variables one argument binds.

        An annotated variable's slot holds its annotating argument's
        sub-vector and term; an unannotated one holds zeros. This mirrors
        the encoder, which mints each variable from its annotation.

        Parameters
        ----------
        ctx : Context
            The outer context.
        scope : tuple of BoundVariable
            The variables the argument binds.
        children : list of TermArg
            The arguments decoded or observed so far.
        vectors : list of torch.Tensor
            The sub-vector of every argument.

        Returns
        -------
        Context
            The extended context.
        """
        inner = ctx
        for variable in scope:
            if variable.annotation is not None:
                annotation = children[variable.annotation]
                inner = inner.push(
                    variable.sort,
                    vectors[variable.annotation],
                    annotation if isinstance(annotation, Term) else None,
                )
            else:
                inner = inner.push(
                    variable.sort, torch.zeros(self.sort_dims[variable.sort]), None
                )
        return inner

    def _decode_child(
        self,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
        budget: int,
    ) -> TermArg:
        sort_decl = self.signature.sorts.get(sort)
        if sort_decl is None:
            raise RuntimeError(f"decoder {self.name!r}: unknown sort {sort!r}")
        if sort_decl.kind == "data":
            return self._decode_data(vec, sort)
        if sort_decl.kind == "index":
            return self._decode_index(vec, ctx, sort)
        return self._decode_object(vec, ctx, sort, budget)

    def _object_candidates(
        self,
        ctx: Context,
        sort: str,
        budget: int,
    ) -> list[str]:
        cands = list(self._candidates_by_sort.get(sort, []))
        if ctx.by_sort(sort):
            cands.append(BOUND_VAR_OP)
        if not cands:
            raise RuntimeError(
                f"decoder {self.name!r}: sort {sort!r} has no constructors "
                f"or in-scope variables"
            )
        if budget <= 0:
            terminating = [
                c
                for c in cands
                if c == BOUND_VAR_OP or self._is_recursion_terminating(c)
            ]
            if not terminating:
                raise RuntimeError(
                    f"decoder {self.name!r}: depth budget exhausted at sort "
                    f"{sort!r}; signature has no recursion-terminating op at "
                    f"this sort. Increase `depth` or add a nullary / data-"
                    f"only constructor."
                )
            cands = terminating
        return cands

    def _is_recursion_terminating(self, op: str) -> bool:
        sig = self.signature
        if op not in sig.constructors:
            return False
        domain = sig.constructors[op].domain
        for s in domain:
            sd = sig.sorts.get(s)
            if sd is None:
                raise RuntimeError(
                    f"decoder {self.name!r}: op {op!r} mentions undeclared sort {s!r}"
                )
            if sd.kind == "object":
                return False
        return True

    def _structure_logits(
        self,
        vec: torch.Tensor,
        sort: str,
        candidates: list[str],
    ) -> torch.Tensor:
        fn = self.structure_fns.get(sort) or self.structure_fns.get("*")
        if fn is None:
            raise RuntimeError(
                f"decoder {self.name!r}: no structure logit producer for sort {sort!r}"
            )
        logits = fn(vec)
        if logits.shape[-1] < len(candidates):
            raise RuntimeError(
                f"decoder {self.name!r}: structure head for {sort!r} produces "
                f"{logits.shape[-1]} logits but the candidate set has "
                f"{len(candidates)}"
            )
        return logits[..., : len(candidates)]

    def _factor(
        self,
        vec: torch.Tensor,
        op: str,
        sort: str,
        n: int,
    ) -> tuple[torch.Tensor, ...]:
        per_sort = self.factor_fns.get(sort) or self.factor_fns.get("*")
        if per_sort is None:
            raise RuntimeError(
                f"decoder {self.name!r}: no factor function for sort {sort!r}"
            )
        fn = per_sort.get(n)
        if fn is None:
            raise RuntimeError(
                f"decoder {self.name!r}: no factor function for sort {sort!r} "
                f"at arity {n} (required by op {op!r})"
            )
        result = fn(vec)
        if not isinstance(result, tuple) or len(result) != n:
            raise RuntimeError(
                f"decoder {self.name!r}: factor for sort {sort!r} arity {n} "
                f"returned {type(result).__name__} of length "
                f"{len(result) if isinstance(result, (tuple, list)) else '?'}"
            )
        return result

    def bound_support(self, limit: int) -> tuple[Term, ...]:
        """Record the complete support at the principal sort, up to a bound.

        Parameters
        ----------
        limit : int
            The most terms the support may have.

        Returns
        -------
        tuple of Term
            The support, also kept as ``support_terms``.

        Raises
        ------
        ValueError
            If the signature binds variables or `complete_support` refuses.
        """
        if not self.signature.is_first_order():
            raise ValueError("finite decoder support requires a first-order signature")
        terms = self.complete_support(self._resolve_sort(None), limit)
        self.support_terms = terms
        self.support_limit = limit
        return terms

    def complete_support(self, sort: str, limit: int) -> tuple[Term, ...]:
        """Every closed term the decoder can produce at a sort, counted first.

        Every constructor the decoder can choose at a reachable sort and
        depth must be productive. Data leaves range over their decoder
        vocabulary, which must be finite, nonempty and free of duplicates.
        The support is counted up to ``limit`` before any term is made.

        Parameters
        ----------
        sort : str
            The root object sort.
        limit : int
            The most terms to materialize; positive.

        Returns
        -------
        tuple of Term
            The full root support, in constructor and vocabulary order.

        Raises
        ------
        ValueError
            If the limit is not positive, a reachable branch can get stuck,
            a reachable sort needs a variable, or the support is larger
            than the limit.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError(
                "a finite decoder support needs a positive candidate bound"
            )
        signature = self.signature
        root = (sort, self.depth)
        dependencies: TopologicalSorter[tuple[str, int]] = TopologicalSorter()
        productions: dict[
            tuple[str, int], tuple[tuple[str, tuple[tuple[str, int], ...]], ...]
        ] = {}
        leaves: dict[tuple[str, int], tuple[TermArg, ...]] = {}
        pending = [root]
        while pending:
            state = pending.pop()
            if state in productions or state in leaves:
                continue
            current, depth = state
            kind = signature.sorts[current].kind
            if kind == "data":
                words = tuple(self.data_vocab.get(current, ()))
                if not words or len(set(words)) != len(words):
                    raise ValueError(
                        f"reachable decoder data sort {current!r} needs a nonempty "
                        "vocabulary without duplicates"
                    )
                leaves[state] = words
                dependencies.add(state)
                continue
            if kind != "object":
                raise ValueError(
                    f"reachable decoder sort {current!r} needs a variable in an "
                    "empty context"
                )
            try:
                choices = self._object_candidates(EMPTY_CONTEXT, current, depth)
            except RuntimeError as error:
                raise ValueError(
                    f"decoder sort {current!r} at depth {depth}: {error}"
                ) from error
            rules = tuple(
                (
                    name,
                    tuple(
                        (
                            child,
                            -1 if signature.sorts[child].kind == "data" else depth - 1,
                        )
                        for child in signature.constructors[name].domain
                    ),
                )
                for name in choices
            )
            children = tuple(child for _, states in rules for child in states)
            productions[state] = rules
            dependencies.add(state, *children)
            pending.extend(children)
        order = tuple(dependencies.static_order())
        counts: dict[tuple[str, int], int] = {}
        overflow = limit + 1
        for state in order:
            if state in leaves:
                counts[state] = min(overflow, len(leaves[state]))
                continue
            total = 0
            for _, states in productions[state]:
                ways = 1
                for child in states:
                    ways = min(overflow, ways * counts[child])
                total = min(overflow, total + ways)
            counts[state] = total
        if counts[root] > limit:
            raise ValueError(
                f"complete decoder support exceeds the {limit} candidate limit"
            )
        terms: dict[tuple[str, int], tuple[TermArg, ...]] = dict(leaves)
        for state in order:
            if state in productions:
                terms[state] = tuple(
                    Term(op=name, args=tuple(arguments))
                    for name, states in productions[state]
                    for arguments in product(*(terms[child] for child in states))
                )
        found = terms[root]
        assert all(isinstance(term, Term) for term in found)
        return tuple(term for term in found if isinstance(term, Term))

    # -----------------------------------------------------------------
    # log_prob
    # -----------------------------------------------------------------

    def log_prob(
        self,
        term: Term,
        vec: torch.Tensor,
        ctx: Context | None = None,
        sort: str | None = None,
    ) -> torch.Tensor:
        """Score an observed term under the decoder's distribution.

        Parameters
        ----------
        term : Term
            The observed term.
        vec : torch.Tensor
            The embedding the term is decoded from.
        ctx : Context or None
            The scope of in-scope bound variables; `EMPTY_CONTEXT`
            when omitted.
        sort : str or None
            The sort of ``term``; the first declared object sort when
            omitted.

        Returns
        -------
        torch.Tensor
            The scalar log-probability of ``term``.

        Raises
        ------
        TypeError
            If ``term`` is not a `Term`, or an argument does not match
            the kind of its sort.
        RuntimeError
            If the term's shape is outside the decoder's support, for
            instance an operation not in the choice set of its sort or
            a data value outside the closed vocabulary.
        """
        if not isinstance(term, Term):
            raise TypeError(
                f"decoder {self.name!r}: log_prob expects a Term, got "
                f"{type(term).__name__}"
            )
        return self._logp_object(
            term,
            vec,
            ctx or EMPTY_CONTEXT,
            self._resolve_sort(sort),
            self.depth,
        )

    def _logp_object(
        self,
        term: Term,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
        budget: int,
    ) -> torch.Tensor:
        cands = self._object_candidates(ctx, sort, budget)
        if term.op == BOUND_VAR_OP:
            if BOUND_VAR_OP not in cands:
                raise RuntimeError(
                    f"decoder {self.name!r}: BoundVar at sort {sort!r} but no "
                    f"in-scope variable of that sort"
                )
            structure_lp = torch.log_softmax(
                self._structure_logits(vec, sort, cands),
                dim=-1,
            )[cands.index(BOUND_VAR_OP)]
            try:
                own, index = variable_of(term)
            except ValueError as error:
                raise RuntimeError(f"decoder {self.name!r}: {error}") from error
            if own != sort:
                raise RuntimeError(
                    f"decoder {self.name!r}: a variable of sort {own!r} stands "
                    f"where a term of sort {sort!r} is required"
                )
            var_lp = self._logp_index(vec, ctx, sort, index)
            return structure_lp + var_lp

        if term.op not in cands:
            raise RuntimeError(
                f"decoder {self.name!r}: op {term.op!r} not in candidate set "
                f"at sort {sort!r}; the term may violate the depth budget or "
                f"reference an unknown op"
            )
        structure_lp = torch.log_softmax(
            self._structure_logits(vec, sort, cands),
            dim=-1,
        )[cands.index(term.op)]

        cons = self.signature.constructors[term.op]
        if len(term.args) != cons.arity:
            raise RuntimeError(
                f"decoder {self.name!r}: op {term.op!r} expects "
                f"{cons.arity} args, got {len(term.args)}"
            )
        if cons.arity == 0:
            return structure_lp
        sub_vecs = self._factor(vec, term.op, cons.codomain, cons.arity)
        total = structure_lp
        for position, child_sort in enumerate(cons.domain):
            inner = self._extend(
                ctx,
                cons.bound_at(position),
                list(term.args[:position]),
                list(sub_vecs),
            )
            total = total + self._logp_child(
                term.args[position],
                sub_vecs[position],
                inner,
                child_sort,
                budget - 1,
            )
        return total

    def _logp_child(
        self,
        child: TermArg,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
        budget: int,
    ) -> torch.Tensor:
        sd = self.signature.sorts.get(sort)
        if sd is None:
            raise RuntimeError(f"decoder {self.name!r}: unknown sort {sort!r}")
        if sd.kind == "data":
            if isinstance(child, Term):
                raise TypeError(
                    f"decoder {self.name!r}: data-sorted arg at sort "
                    f"{sort!r} must be a raw Python value, got Term"
                )
            return self._logp_data(child, vec, sort)
        if sd.kind == "index":
            if not isinstance(child, int):
                raise TypeError(
                    f"decoder {self.name!r}: index-sorted arg at sort "
                    f"{sort!r} must be an int, got {type(child).__name__}"
                )
            return self._logp_index(vec, ctx, sort, child)
        if not isinstance(child, Term):
            raise TypeError(
                f"decoder {self.name!r}: object-sorted arg at sort {sort!r} "
                f"must be a Term, got {type(child).__name__}"
            )
        return self._logp_object(child, vec, ctx, sort, budget)

    def _logp_data(
        self,
        token: DataLeaf,
        vec: torch.Tensor,
        sort: str,
    ) -> torch.Tensor:
        vocab = self.data_vocab.get(sort)
        if not vocab:
            raise RuntimeError(
                f"decoder {self.name!r}: data sort {sort!r} has no vocabulary"
            )
        if token not in vocab:
            raise RuntimeError(
                f"decoder {self.name!r}: token {token!r} not in vocabulary "
                f"for data sort {sort!r}"
            )
        fn = self.primitive_fns.get(sort) or self.primitive_fns.get("*")
        if fn is None:
            raise RuntimeError(
                f"decoder {self.name!r}: no primitive head for data sort {sort!r}"
            )
        logits = fn(vec)
        if logits.shape[-1] < len(vocab):
            raise RuntimeError(
                f"decoder {self.name!r}: primitive head for {sort!r} produces "
                f"{logits.shape[-1]} logits but the vocabulary has "
                f"{len(vocab)} tokens"
            )
        return torch.log_softmax(logits[..., : len(vocab)], dim=-1)[vocab.index(token)]

    def _logp_index(
        self,
        vec: torch.Tensor,
        ctx: Context,
        sort: str,
        index: int,
    ) -> torch.Tensor:
        in_scope = ctx.by_sort(sort)
        if not in_scope:
            raise RuntimeError(
                f"decoder {self.name!r}: no in-scope variable of sort {sort!r}"
            )
        choices = [i for i, _ in in_scope]
        if index not in choices:
            raise RuntimeError(
                f"decoder {self.name!r}: index {index} not in scope at sort "
                f"{sort!r}; in-scope indices: {choices}"
            )
        embeds = [e.embedding for _, e in in_scope]
        logits = self.binder_select_fn(vec, embeds).reshape(-1)
        if logits.shape[0] != len(choices):
            raise RuntimeError(
                f"decoder {self.name!r}: binder_select produced "
                f"{logits.shape[0]} logits for {len(choices)} in-scope "
                f"variables"
            )
        return torch.log_softmax(logits, dim=-1)[choices.index(index)]


def decoder_draw_message(name: str) -> str:
    """The refusal of a program ``sample`` or ``observe`` from a decoder.

    A decoder's name denotes the structural computation, not a law. The
    decoder's law at a code is a value a step draws from; a decoder whose
    support is bounded declares it.

    Parameters
    ----------
    name : str
        The decoder's name.

    Returns
    -------
    str
        The message.
    """
    return (
        f"{name!r} is a decoder, not a law; a program step draws a term from "
        f"its law at a code, as in `sample {name}.law(code)`, which a decoder "
        "declared with `max_candidates` has. A loss scores a term under it, "
        f"as in `loss l [on=decoder({name})]` with body "
        f"`-{name}.log_prob(term, code)`, and `{name}.sample(code)` samples "
        "terms in Python"
    )


__all__ = [
    "Decoder",
]
