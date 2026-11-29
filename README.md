# Dependent Types, Rungs 1–3 — a minimal kernel, sealed

A reference implementation of a minimal dependent type theory:
**Π-types + universes + conversion (alpha / beta / eta-for-functions).**
Plain Python, no dependencies, no build step. The spec is
[`RULES_DT.md`](RULES_DT.md); the code is the spec in executable form.

## What it is

- **One idea:** a type is a term. Once a type can mention a term,
  checking must evaluate — a type like `(λA:Type 0. A -> A) B` is a
  program the checker has to run to `B -> B` before it can compare.
  Conversion is the whole of this rung.
- **Five rules, nothing else:** Var, Type (`Type i : Type (i+1)`),
  Lam, Pi (at `max` of the levels), App (with substitution).
  No elaborator, no tactics, no `sorry`, no axioms.
- **The cut, stated plainly:** Nat (rung 2) and Prop (rung 3) are
  now in; cumulativity and universe polymorphism remain deferred.
  See "The cut" in `RULES_DT.md` for why each is deferred rather
  than missing.

## How to run it (stranger test)

Requires only Python 3.10+ (developed on 3.12). From this directory:

```sh
./run_tests.sh
```

or by hand:

```sh
python3 test_kernel_dt.py            # reference suite: 20/20
python3 test_kernel_dt_prop.py        # Prop suite: 29/29
python3 independent_check_prop.py     # Prop weights kernel: six checks, incl. fresh lockstep 72/72
python3 test_kernel_dt_independent.py # independent suite: 37/37
python3 compare_dt.py                # both kernels, 43 cases: 43/43 verdict + failure-path agreement
python3 hostile_dt.py                # 10 hostile probes: 10/10
python3 battery_dt.py                # adversarial battery incl. 500-case fuzz: 500/500
python3 merge_seal.py                # merges battery + hostile into sealing-pass-result.json
python3 examples_dt.py               # 20 guided examples: 20/20
python3 test_repl.py                 # REPL parser verified against the kernel: 29/29
```

To play with it live, run `python3 repl_dt.py` — type a term like
`\A:Type 0. \x:A. x` and get its type back, or `<term> : <type>` for
an ACCEPT/REJECT with the failure path. `:defeq t == u`, `:decl`,
`:ctx`, `:help`, `:quit` inside the loop. The parser is a front end,
not part of the sealed kernel: it is verified in `test_repl.py`,
which re-expresses every example in surface syntax and checks the
verdicts match (29/29, including the a2 capture case).

`compare_dt.py`, `battery_dt.py` and `hostile_dt.py` rewrite the
`*.json` result files in place; the committed copies are the sealed
receipts from 2026-11-25. Re-running them should reproduce the same
verdicts. Note the pipeline order matters: `compare_dt.py` writes a
two-key `sealing-pass-result.json` (comparison + observer
measurement only); `merge_seal.py` rebuilds the full merged receipt
from it plus the battery and hostile files, and `run_tests.sh`
asserts the merged receipt is actually sealed.

Repair note (2026-11-25, found by this package's own stranger
test): the original `merge_seal.py` hardcoded the *pre-fix* state —
sealed False, battery capture "4/5 (a2 disagrees)", the a2
disagreement live — because it was written before the rename-on-entry
fix and never updated. Re-running it regenerated a NOT-sealed receipt
that contradicted the sealed file sitting next to it. It now reads
the agreement numbers from the battery/hostile files, keeps the a2
story as a `resolved_disagreements` entry (adjudication + fix
preserved, not erased), and refuses to present an unsealed result as
sealed. `sealing-pass-result-v1-not-sealed.json` is the pre-fix
record, kept for provenance.

## How to play

`examples_dt.py` is the guided tour: 8 proofs that pass, 5 terms
that fail (each showing the failure path), 4 "break it yourself"
proofs with a TRY line naming the one change that flips the verdict,
and 3 definitional-equality checks. Every example asserts its
expected verdict, so the file fails loudly if the kernel ever changes
under it — a readable second test suite, not just prints. The REPL
is the same loop made immediate: try a term, see the verdict, adjust,
try again.

## Why two kernels

`kernel_dt.py` is the reference kernel (named variables,
head-beta `whnf`, fn-first traversal). `kernel_dt_independent.py`
was derived from `RULES_DT.md` alone and is deliberately different
in three ways — de Bruijn indices (capture structurally impossible),
arg-first traversal, full beta-normalization instead of `whnf` — so
that agreement between the two is evidence about the rules, not
about shared code. The sealing pass ran both on the same 43 cases
plus a 500-case fuzz: **43/43 and 500/500 verdict agreement**.

The sealing pass caught a real bug this way: a capture bug in the
reference kernel's Lam→Pi construction (case `a2`), fixed by
rename-on-entry — freshen the binder before extending the context,
never a blind rename (which would regress the dependent-family
case). Both regression tests are in `test_kernel_dt.py`. The
pre-fix not-sealed record is kept in this package as
`sealing-pass-result-v1-not-sealed.json`, so the before/after is
auditable from the repo alone.

## What it proves (and what it doesn't)

- It proves the fragment checks: dependent identity, dependent
  const, type-level functions, conversion through a beta-redex, S
  with universe variables — and rejects Girard's `Type 0 : Type 0`
  and four other bad terms, each with a recorded failure path.
- It does **not** prove anything about a real proof
  (the Riemann Zero Lean proof is the north star, several rungs
  away). Nat is sealed (rung 2, in this package) and Prop is sealed
  (rung 3: plain kernel 29/29, seal 70/70 verdict + 70/70
  failure-path, fuzz 300/300). The weights kernel — this checker
  as matrices — is now in this package too: design in `WEIGHTS.md`,
  RefMachine in `weights_kernel_dt.py`, MatrixMachine in
  `matrix_machine_dt.py` (lockstep 72/72 over rungs 1–3, count
  1,487,756), Still floor 48,244 shared weights, Layer 1
  (5,178 Layer 0) (`STILL-CHECKER-DT-PROP.md`).

## Handoff

- **Receiver:** any stranger who wants to check the fragment
  unaided — the plain kernel, the weights kernel, and the Still
  floor are all in this package. The next rung (a real proof term)
  is the open work.
- **Maintainer:** zeeker__, with Quine (Muse) as the
  continuity layer. Rung 1 sealed 2026-11-25; rung 2 Nat sealed
  the same day; the weights kernel sealed the same evening.
  Rung 3 Prop sealed 2026-11-26 (plain kernel) and 2026-11-28
  (weights kernel + floor) — the rung is complete. The next rung
  (a fragment that can say real mathematics) is the open work.
- **Status:** sealed, published 2026-11-26 —
  https://github.com/zeek20freak/dependent-types-in-weights.
  MatrixMachine lockstep 41/41 (count 1,338,752
  nonzero parameters, ±500 soft — two registry entries are
  estimates, disclosed in `MATRIX_MACHINE_STATUS.md`); independent
  check 41/41 under a fresh harness (its script was lost to /tmp
  cleanup — the numbers and hashes are recorded in
  `MATRIX_MACHINE_STATUS.md`, not re-runnable from this package);
  Still floor 47,687 shared weights (49,196 pruning-only), 3.56%
  of the registry — the machine is 96.3% never-read against the
  41-case bar. The floor is layered, named in
  `STILL-CHECKER-DT.md`: Layer 0, machine proper, 4,648 shared
  (6,157 pruning-only); Layer 1, as shipped, 47,687 shared
  (49,196 pruning-only). Both layers are always reported
  together. The publish gate was met — the weights kernel
  exists — and the repo is live.

  **Rung 3 complete, 2026-11-28** — Prop, plain kernel +
  weights kernel + floor, folded 2026-11-28. Plain kernel v0.3:
  Prop suite 29/29, seal 70/70 verdict + 70/70 failure-path,
  fuzz 300/300 (`sealing-pass-result-rung3.json`). Weights kernel:
  lockstep 72/72 (check 45 + infer 13 + defeq 14), W_CTRL
  173×128, count 1,487,756 nonzero parameters (exact match to the
  re-derived prediction), independent check passes all six checks
  in the package (`independent_check_prop.py`) — the rung-2
  harness loss is not repeated. Still floor on the 72-case bar:
  Layer 1, as shipped, 49,963 pruning-only (3.36%) / 48,244
  shared (3.24%); Layer 0, machine proper, 6,897 pruning-only
  (0.46%) / 5,178 shared (0.35%) (`STILL-CHECKER-DT-PROP.md`).
  Design in `prop-weights-kernel-design.md`, build log in
  `prop-weights-kernel-build-log.md`.
