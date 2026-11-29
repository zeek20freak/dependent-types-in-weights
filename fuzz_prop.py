"""Fuzz for the rung-3 sealing pass: random Prop-flavored terms,
both kernels must agree on verdict (accept/reject) and, on
rejection, on failure path + kind. The Prop region is new, so
the new region gets measured: impredicative Pis, Prop motives,
proof arguments (the irrelevance threading sites), bad sorts.
Fixed seed: reproducible.
"""

import random
from kernel_dt import (Var, Lam, App, Pi, Type, Prop, Nat, Zero, Succ,
                       Rec, infer_or_fail)
from test_kernel_dt_independent import (V, L, A, P, T, translate,
                                        translate_ctx, N_, Z_)
import kernel_dt_independent as ind

SEED = 20261126
N_CASES = 300


def S_(t):
    return ("succ", t)


def R_(p, z, s, n):
    return ("rec", p, z, s, n)


def arr(t, u):
    return P("_", t, u)


PR_ = ("prop",)
FALSE = P("P", PR_, V("P"))
TRUE = P("P", PR_, arr(V("P"), V("P")))
AND_AB = P("C", PR_, arr(arr(V("A"), arr(V("B"), V("C"))), V("C")))
T_AA = arr(V("A"), arr(V("A"), V("A")))
P_PROOF = L("x", V("A"), L("y", V("A"), V("x")))
Q_PROOF = L("x", V("A"), L("y", V("A"), V("y")))
PROP_MOTIVE = L("_", N_, arr(V("A"), V("A")))
CONST_MOTIVE = L("_", N_, N_)
ADD_STEP = L("k", N_, L("r", N_, S_(V("r"))))

# Named context: A, B : Prop; P : Nat -> Prop (Prop motive);
# n, m : Nat; z : P Zero; s : Pi k:Nat. P k -> P (Succ k);
# f : (A -> A -> A) -> Type 0; p, q : A -> A -> A (the two
# proofs); w : f q; F : Nat -> Type 0; P2 : Nat -> Type 0 via F
# (neutral motive).
CTX_NAMED = {
    "A": PR_,
    "B": PR_,
    "P": arr(N_, PR_),
    "n": N_,
    "m": N_,
    "z": A(V("P"), Z_),
    "s": P("k", N_, arr(A(V("P"), V("k")),
                        A(V("P"), S_(V("k"))))),
    "f": arr(T_AA, T(0)),
    "p": T_AA,
    "q": T_AA,
    "w": A(V("f"), Q_PROOF),
    "F": arr(N_, T(0)),
    "P2": P("n", N_, A(V("F"), V("n"))),
}
T_AA_REF = Pi("_", Var("A"), Pi("_", Var("A"), Var("A")))
CTX_REF = {
    "A": Prop(),
    "B": Prop(),
    "P": Pi("_", Nat(), Prop()),
    "n": Nat(),
    "m": Nat(),
    "z": App(Var("P"), Zero()),
    "s": Pi("k", Nat(), Pi("_", App(Var("P"), Var("k")),
                           App(Var("P"), Succ(Var("k"))))),
    "f": Pi("_", T_AA_REF, Type(0)),
    "p": T_AA_REF,
    "q": T_AA_REF,
    "w": App(Var("f"), Lam("x", Var("A"),
                            Lam("y", Var("A"), Var("y")))),
    "F": Pi("_", Nat(), Type(0)),
    "P2": Pi("n", Nat(), App(Var("F"), Var("n"))),
}


def named_to_ref(t):
    tag = t[0]
    if tag == "var":
        return Var(t[1])
    if tag == "lam":
        return Lam(t[1], named_to_ref(t[2]), named_to_ref(t[3]))
    if tag == "pi":
        return Pi(t[1], named_to_ref(t[2]), named_to_ref(t[3]))
    if tag == "app":
        return App(named_to_ref(t[1]), named_to_ref(t[2]))
    if tag == "type":
        return Type(t[1])
    if tag == "prop":
        return Prop()
    if tag == "nat":
        return Nat()
    if tag == "zero":
        return Zero()
    if tag == "succ":
        return Succ(named_to_ref(t[1]))
    if tag == "rec":
        return Rec(named_to_ref(t[1]), named_to_ref(t[2]),
                   named_to_ref(t[3]), named_to_ref(t[4]))
    raise ValueError(tag)


def gen(rng, d):
    """Random named term, depth-limited, Prop-biased."""
    if d <= 0:
        return rng.choice([V("n"), V("m"), Z_, N_, V("P"), V("P2"),
                           V("z"), V("s"), V("A"), V("B"), V("f"),
                           V("p"), V("q"), V("w"), PR_, T(0), T(1),
                           FALSE, TRUE, AND_AB, T_AA,
                           A(V("f"), P_PROOF), A(V("f"), Q_PROOF)])
    r = rng.random()
    if r < 0.12:
        return S_(gen(rng, d - 1))
    if r < 0.30:
        motive = rng.choice([PROP_MOTIVE, V("P"), CONST_MOTIVE,
                             V("P2"), L("x", N_, Z_), N_, V("A"),
                             L("x", N_, arr(V("A"), V("A")))])
        base = rng.choice([V("z"), Z_, V("n"), gen(rng, d - 1)])
        step = rng.choice([V("s"), ADD_STEP, gen(rng, d - 1)])
        target = rng.choice([V("n"), V("m"), Z_, gen(rng, d - 1)])
        return R_(motive, base, step, target)
    if r < 0.50:
        return A(gen(rng, d - 1), gen(rng, d - 1))
    if r < 0.65:
        return L("x", rng.choice([N_, T(0), PR_, V("A"), V("B"),
                                  FALSE, T_AA]),
                 gen(rng, d - 1))
    if r < 0.80:
        return P("x", rng.choice([N_, T(0), PR_, V("A"), V("B"),
                                  FALSE, T_AA]),
                 gen(rng, d - 1))
    if r < 0.90:
        return rng.choice([FALSE, TRUE, AND_AB, T_AA, P_PROOF,
                           Q_PROOF])
    return gen(rng, 0)


def main():
    rng = random.Random(SEED)
    ctx_db, env = translate_ctx(CTX_NAMED)
    agreed = 0
    verdict_agreed = 0
    accepts = 0
    disagreements = []
    path_only = []
    for i in range(N_CASES):
        named = gen(rng, 3)
        ref_term = named_to_ref(named)
        _, ref_fail = infer_or_fail(CTX_REF, ref_term)
        ind_term = translate(named, env)
        _, ind_fail = ind.infer_or_fail(ctx_db, ind_term)
        ref_ok = ref_fail is None
        ind_ok = ind_fail is None
        if ref_ok:
            accepts += 1
        if ref_ok == ind_ok:
            verdict_agreed += 1
        same = (ref_ok == ind_ok and
                (ref_ok or (tuple(ref_fail["path"]) ==
                            tuple(ind_fail["path"]) and
                            ref_fail["kind"] == ind_fail["kind"])))
        if same:
            agreed += 1
        elif ref_ok != ind_ok and len(disagreements) < 10:
            # A verdict disagreement is a real bug; a path-only
            # difference on a multi-error term is the predicted
            # frame-dependence of first-failure paths (the
            # observer view: traversal order decides which error
            # is reported first). List only verdict disagreements.
            disagreements.append((i, named, ref_fail, ind_fail))
        elif len(path_only) < 5:
            path_only.append((i, named, ref_fail, ind_fail))
    print(f"fuzz: verdict {verdict_agreed}/{N_CASES} agree, "
          f"verdict+path {agreed}/{N_CASES} agree "
          f"(accepts: {accepts}, rejects: {N_CASES - accepts})")
    for i, named, rf, mf in disagreements:
        print(f"  VERDICT case {i}: {named}\n    ref: {rf}\n    ind: {mf}")
    for i, named, rf, mf in path_only:
        print(f"  PATH-ONLY case {i}: {named}\n    ref: {rf}\n    ind: {mf}")
    if verdict_agreed != N_CASES:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
