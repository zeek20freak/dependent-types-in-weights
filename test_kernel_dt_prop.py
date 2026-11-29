"""Tests for the v0.3 dependent kernel (rung 3: Prop + impredicative
Pi + proof irrelevance).

Prop is the second axis: a sort below every Type, an impredicative
Pi rule (a Pi into Prop is a Prop, whatever the domain), and proof
irrelevance in defeq (two proofs of the same proposition are equal,
threaded through defeq at App, eta, Rec-base, Rec-step). The rung-1
suite (test_kernel_dt.py, 20/20) and the rung-2 suite
(test_kernel_dt_nat.py, 21/21) must still pass unchanged.
"""

from kernel_dt import (Var, Lam, App, Pi, Type, Prop, Nat, Zero, Succ,
                       Rec, check, check_or_fail, infer_or_fail, defeq,
                       CheckError)

A = Var("A")
B = Var("B")
P = Var("P")
T0, T1 = Type(0), Type(1)
N = Nat()
Z = Zero()
PROP = Prop()

# False = Π P:Prop. P. True = Π P:Prop. P -> P.
FALSE = Pi("P", PROP, P)
TRUE = Pi("P", PROP, Pi("_", P, P))


def arr(t, u):
    """Non-dependent arrow, as a Pi with an unused binder."""
    return Pi("_", t, u)


# Step for addition (reused by the Rec rejections): λk:Nat. λr:Nat. Succ r.
add_step = Lam("k", N, Lam("r", N, Succ(Var("r"))))

# The irrelevance pair: two proofs of A -> A -> A that are NOT
# convertible (different normal forms: λ x y. x vs λ x y. y).
T_AA = Pi("x", A, Pi("y", A, A))
p_proof = Lam("x", A, Lam("y", A, Var("x")))
q_proof = Lam("x", A, Lam("y", A, Var("y")))

results = []


def expect_ok(name, term, type_, ctx=None):
    fail = check_or_fail(ctx or {}, term, type_)
    if fail is None:
        results.append((True, f"PASS  {name}"))
    else:
        results.append((False, f"FAIL  {name}: rejected with {fail}"))


def expect_reject(name, term, type_, path, kind, ctx=None):
    fail = check_or_fail(ctx or {}, term, type_)
    if fail is None:
        results.append((False, f"FAIL  {name}: accepted but should reject"))
    elif tuple(fail["path"]) == tuple(path) and fail["kind"] == kind:
        results.append((True,
                        f"PASS  {name} (rejected at {list(fail['path'])}, "
                        f"{fail['kind']})"))
    else:
        results.append((False,
                        f"FAIL  {name}: rejected at {list(fail['path'])}, "
                        f"{fail['kind']} — expected {list(path)}, {kind}"))


def expect_infer_reject(name, term, path, kind, ctx=None):
    _, fail = infer_or_fail(ctx or {}, term)
    if fail is None:
        results.append((False, f"FAIL  {name}: inferred but should reject"))
    elif tuple(fail["path"]) == tuple(path) and fail["kind"] == kind:
        results.append((True,
                        f"PASS  {name} (rejected at {list(fail['path'])}, "
                        f"{fail['kind']})"))
    else:
        results.append((False,
                        f"FAIL  {name}: rejected at {list(fail['path'])}, "
                        f"{fail['kind']} — expected {list(path)}, {kind}"))


def expect_defeq(name, ctx, t, u, want):
    try:
        got = defeq(ctx, t, u)
    except CheckError as e:
        results.append((False, f"FAIL  {name}: defeq raised {e}"))
        return
    if got == want:
        results.append((True, f"PASS  {name} (defeq = {got})"))
    else:
        results.append((False, f"FAIL  {name}: defeq = {got}, want {want}"))


def expect_defeq_ty(name, ctx, t, u, want, ty):
    """defeq with the common type threaded (the irrelevance entry)."""
    try:
        got = defeq(ctx, t, u, ty=ty)
    except CheckError as e:
        results.append((False, f"FAIL  {name}: defeq raised {e}"))
        return
    if got == want:
        results.append((True, f"PASS  {name} (defeq = {got})"))
    else:
        results.append((False, f"FAIL  {name}: defeq = {got}, want {want}"))


ctx_a = {"A": PROP}
ctx_ab = {"A": PROP, "B": PROP}
ctx_p = {"P": PROP}

# --- Prop, basic -----------------------------------------------------------

expect_ok("Prop : Type 0", PROP, T0)
expect_ok("False : Prop", FALSE, PROP)
expect_ok("True : Prop", TRUE, PROP)
expect_ok("True's proof: λ P:Prop. λ x:P. x",
          Lam("P", PROP, Lam("x", P, Var("x"))), TRUE)
expect_ok("False elimination: λ f:False. f (A -> A)",
          Lam("f", FALSE, App(Var("f"), arr(A, A))),
          arr(FALSE, arr(A, A)), ctx=ctx_a)
expect_ok("P -> P : Prop", Pi("_", P, P), PROP, ctx=ctx_p)
expect_ok("λ x:P. x : P -> P (Prop as a binder type)",
          Lam("x", P, Var("x")), Pi("_", P, P), ctx=ctx_p)

# --- The impredicative Pi --------------------------------------------------

# A proposition quantifying over all of Type 0 stays a proposition.
expect_ok("Π A:Type 0. (A -> False) -> False : Prop",
          Pi("A", T0, Pi("_", arr(Var("A"), FALSE), FALSE)), PROP)
# Same shape, Type codomain: quantifying over Type 0 lands in Type 1.
expect_ok("Π A:Type 0. A -> A : Type 1 (predicative control)",
          Pi("A", T0, arr(Var("A"), Var("A"))), T1)
# Small domain, Prop codomain: still impredicative.
expect_ok("Π x:Nat. (A -> A) : Prop",
          Pi("x", N, arr(A, A)), PROP, ctx=ctx_a)
# Small domain, Type codomain: predicative, Type 0.
expect_ok("Π x:Nat. Nat : Type 0",
          Pi("x", N, N), T0)

# --- And, as a Pi into Prop -----------------------------------------------

AND = Pi("C", PROP, Pi("f", arr(A, arr(B, Var("C"))), Var("C")))
expect_ok("And A B : Prop", AND, PROP, ctx=ctx_ab)
expect_ok("And's constructor: λ a b C f. f a b",
          Lam("a", A, Lam("b", B, Lam("C", PROP,
              Lam("f", arr(A, arr(B, Var("C"))),
                  App(App(Var("f"), Var("a")), Var("b")))))),
          arr(A, arr(B, AND)), ctx=ctx_ab)

# --- Rec into Prop ---------------------------------------------------------

# P = λ_:Nat. (A -> A): a Prop motive. Induction proving A -> A.
ctx_rec_prop = {"A": PROP, "n": N}
motive_prop = Lam("_", N, arr(A, A))
base_prop = Lam("x", A, Var("x"))
step_prop = Lam("k", N, Lam("r", arr(A, A), Var("r")))
expect_ok("Rec into Prop: induction proving A -> A",
          Rec(motive_prop, base_prop, step_prop, Var("n")),
          arr(A, A), ctx=ctx_rec_prop)

# --- Irrelevance, verdict level -------------------------------------------

# f : Π x:(A -> A -> A). Type 0; x : f q; check x against f p.
ctx_irr = {"A": PROP,
           "f": Pi("x", T_AA, T0),
           "x": App(Var("f"), q_proof)}
expect_ok("irrelevance at the verdict: f q's term checks at f p",
          Var("x"), App(Var("f"), p_proof), ctx=ctx_irr)

# --- Terms that must fail, with the failure path --------------------------

expect_reject("Prop : Prop",
              PROP, PROP, path=(), kind="mismatch")
expect_reject("Type 0 : Prop",
              T0, PROP, path=(), kind="mismatch")
expect_infer_reject("Pi codomain is not a sort: Π x:Nat. Zero",
                    Pi("x", N, Z),
                    path=("body",), kind="not-a-type")
expect_infer_reject("Pi domain is not a sort: Π x:Zero. Nat",
                    Pi("x", Z, N),
                    path=("domain",), kind="not-a-type")
expect_infer_reject("binder annotation is not a sort: λ x:Zero. x",
                    Lam("x", Z, Var("x")),
                    path=("binder",), kind="not-a-type")
expect_reject("λ x:Prop. x : Nat -> Nat (binder mismatch)",
              Lam("x", PROP, Var("x")), arr(N, N),
              path=("binder",), kind="mismatch")

# Rung-2 regressions: the motive codomain must BE a sort (Prop or
# Type i), not merely be a type.
expect_infer_reject("motive codomain is not a sort: P : Nat -> Nat",
                    Rec(Lam("x", N, Z), Z, add_step, Z),
                    path=("motive",), kind="not-a-type")
ctx_neutral = {"F": Pi("n", N, T0),
               "P": Pi("n", N, App(Var("F"), Var("n")))}
expect_infer_reject("motive codomain is neutral, not a sort",
                    Rec(Var("P"), Z, add_step, Z),
                    path=("motive",), kind="not-a-type", ctx=ctx_neutral)

# --- Definitional equality, direct -----------------------------------------

# The discriminator: the two proofs are not convertible, but they
# are equal when the type is threaded — their type is a Prop.
expect_defeq_ty("irrelevance: λ x y. x ≡ λ x y. y at A -> A -> A",
                ctx_a, p_proof, q_proof, True, T_AA)
expect_defeq("no type threaded: λ x y. x ≢ λ x y. y",
             ctx_a, p_proof, q_proof, False)
# The App case threads the type itself (no explicit ty passed):
# f p ≡ f q, because the args share a Prop domain.
ctx_f = {"A": PROP, "f": Pi("x", T_AA, T0)}
expect_defeq("App threading: f p ≡ f q",
             ctx_f, App(Var("f"), p_proof), App(Var("f"), q_proof), True)
# Control: different functions still differ.
ctx_fg = {"A": PROP,
          "f": Pi("x", T_AA, T0), "g": Pi("x", T_AA, T0)}
expect_defeq("App control: f p ≢ g q",
             ctx_fg, App(Var("f"), p_proof), App(Var("g"), q_proof), False)
# Propositions are compared structurally — irrelevance is about
# proofs, not propositions.
expect_defeq("False ≡ False", {}, FALSE, FALSE, True)
expect_defeq("False ≢ True", {}, FALSE, TRUE, False)


# --- Report ---------------------------------------------------------------

for ok, line in results:
    print(line)
passed = sum(1 for ok, _ in results if ok)
print(f"\n{passed}/{len(results)} passed")
if passed != len(results):
    raise SystemExit(1)
