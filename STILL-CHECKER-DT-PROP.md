# STILL-CHECKER-DT-PROP.md — The Still on the Prop DT checker

**Date:** 2026-11-29. **Net:** the Prop MatrixMachine
(`matrix_machine_dt.py`, W_CTRL 173×128, 128 actions).
**Bar:** full lockstep 72/72 (RefMachine vs MatrixMachine,
step-for-step) AND verdicts matching `kernel_dt.py` (DT 20/20,
Nat 21/21, Prop 29/29). A prune holds only if both pass.
**Script:** `still_checker_dt_prop.py` (copied from
`still_checker_dt.py`, updated for the 72-case bar and the new
registry; the rung-1/2 script and results are untouched).

## Method

Same four phases as `still_checker_dt.py`, re-run against the new
registry (design §3.5). Results in
`still-checker-dt-prop-result.json` (floor, twins, batch confirm,
per-entry results, coverage); per-entry ledger in
`still-checker-dt-prop-map.json`.

- **Phase 0 — baseline lockstep.** Re-ran the bar unpatched:
  72/72 in 157s (maxima ctrl=14 reg=18 ctx=9 wstack=7 steps=1344).
- **Phase 1 — coverage.** One instrumented run of all 72 cases
  (MatrixMachine alone, 10,476 steps, verdicts 72/72). Two
  Prop-specific instrumentation updates: the `_case_verdict`
  infer branch now handles the infer-accept form (the two new
  infer cases), and `_run_one` passes the defeq `ty` (the OQ3
  direct form); the level-max wrapper now targets
  `_act_ret_pi_body_w_ok_type` (the split's TYPE half — the old
  `_act_ret_pi_body_w_ok` no longer exists); the catch wrapper
  attributes the fired catch kind topmost-wins (eta vs
  CMP_TY/CMP_APP_TY).
- **Phase 2 — whole-entry prunes.** Disable each of the 27
  registry entries (zero a stored matrix, or no-op the code
  path), staged screen (4 heavy cases first, then all 72
  verdicts) then the full lockstep if the screen passes.
  24 break at the screen (0–3s each); 3 hold at lockstep.
- **Phase 3 — batch confirm + transpose twins.** Zero all
  never-read stored weights as one batch; screen, then the full
  lockstep. Then check which stored-matrix pairs survive as
  exact transposes after the batch prune; a surviving pair
  stores one copy.

## Result

| | weights | share of baseline |
|---|---|---|
| Baseline | 1,487,756 | 100% |
| Coverage floor, pruning only | 49,971 | 3.36% |
| Floor, pruning only (eta folded in) | **49,963** | **3.36%** |
| Floor, pruning + sharing | **48,244** | **3.24%** |

Layer 0 (machine proper, gating as scaffolding):

| | weights | share of baseline |
|---|---|---|
| Floor, pruning only (eta folded in) | **6,897** | **0.46%** |
| Floor, pruning + sharing | **5,178** | **0.35%** |

Both layers always reported together; neither quoted alone as
"the floor." The layer boundary is unchanged: the `__init__` ctx
writes (direct assignment, bypassing the write path). The `ty`
register is action-written state, not `__init__` state, so it
does not move the boundary. The gating read is 43,066 (Layer 1 −
Layer 0), up from 43,039 — the ctx is one entry deeper (MAX_CTX 9)
and the register file is one register wider (POOL_SIZE 18).

The coverage floor counts the weights ever read. The eta entry
prune genuinely holds (see below), so its 8 read weights are
removable and the pruning-only floor drops 49,971 → 49,963.
The catch-resumptions entry read 0 weights, so its hold changes
nothing. Sharing the three surviving transpose pairs saves 1,719.

## The three holds

- **eta error-catch construction (2,341) — HOLD at lockstep
  (166s).** Genuine, as in rung 1/2: `_try_catch_error` is called
  on errors but never returns True in the bar — no catch ever
  fires. Forcing it to always return False changes nothing.
- **catch resumptions (CMP_TY, CMP_APP_TY) (2,500) — HOLD at
  lockstep (170s).** Genuine, new in this run: the two new catch
  resumptions never fire in the bar (design §1.7, confirmed by
  the coverage — `cmp_catch_any` False). Shares the
  `_try_catch_error` code path with the eta catch, so the two
  entries' holds are one finding, not two.
- **register-file per-register gating (921,150) — HOLD at
  lockstep (166s), but VACUOUS.** Same as rung 1/2: the prune
  replaces `write_tree_reg` with a no-op, and `write_tree_reg`
  is never called (dead code). It does not test the `__init__`
  ctx writes. The gating's floor share (43,066) comes entirely
  from those `__init__` writes, so it stands in the Layer 1
  floor under the registry model.

## The twins

Three transpose pairs survive the batch prune (exact transposes
after zeroing never-read weights) — the same three as rung 1/2:

- `ctx shift-down` / `ctx shift-up` — saves 101
- `ctrl shift-down` / `ctrl shift-up` — saves 1,193
- `wstack shift-down` / `wstack shift-up` — saves 425

Sharing saves **1,719** total (was 1,509). The other predicted
pairs (ptr perms, node-read) are not transposes of each other.

## Design §3.5 predictions, confirmed by measurement

- The two new catch resumptions measure never-fired
  (`cmp_catch_any` False; the prune holds). ✓
- The `CMP_TY_W` notprop path measures heavily fired: 29 firings
  vs 3 for the prop path (every threaded comparison at a non-Prop
  type passes through it). ✓
- 115 of 128 actions fire (13 never fired — the error variants
  the bar's cases do not reach).

## Per-entry coverage (read / total)

| entry | read | total |
|---|---|---|
| register-file per-register gating | 43,066 | 921,150 |
| ctrl shift-down | 1,193 | 135,681 |
| ctrl shift-up | 1,193 | 135,681 |
| node-write (write + erase) | 103 | 102,350 |
| node-read slot extraction (E_p) | 505 | 51,175 |
| wstack shift-down | 425 | 37,362 |
| wstack shift-up | 425 | 37,362 |
| ctx shift-down | 101 | 16,544 |
| ctx shift-up | 101 | 16,544 |
| frame write routing | 283 | 10,437 |
| walk-item write routing | 261 | 6,227 |
| catch resumptions (CMP_TY, CMP_APP_TY) | 0 | 2,500 |
| eta error-catch construction | 8 | 2,341 |
| ptr parent permutation | 9 | 2,046 |
| ctx slot write routing | 38 | 2,068 |
| liveness OR (live bits) | 328 | 1,908 |
| fail-path construction | 112 | 1,428 |
| ptr left-child permutation | 56 | 1,023 |
| ptr right-child permutation | 56 | 1,023 |
| ptr rec-base permutation | 8 | 511 |
| node-read sel mux | 356 | 500 |
| control derived-bit threshold layers | 307 | 363 |
| control matrix W_CTRL + bias | 473 | 474 |
| free-stack push/pop routing | 36 | 36 |
| comparison bits (idx/depth/level) | 512 | 512 |

## Per-entry prune results (all 27)

24 break at the screen; the failing case and symptom are in
`still-checker-dt-prop-result.json` under `entry_results`. The
pattern: every load-bearing entry breaks on the first heavy
case ("check induction principle" or "check Type 0 : Type 0
(Girard)") within 0–3s, usually as mode ERROR, a register-pool
exhaustion, or "control fired total 0.0". The three holds are
the gating (vacuous), eta (genuine), and catch resumptions
(genuine).

## Caveats (read before quoting the floor)

- **The floor is against the 72-case bar, not a universal
  minimum.** A case outside the bar could read weights this
  floor prunes.
- **±500 softness, inherited.** Comparison bits (512) is a bare
  literal; the derived-bit threshold layers (363) have a ~130
  estimated component (w_gt). The floor inherits that ±500.
- **Possible double count (up to ~512).** Comparison bits and
  the derived-bit layers appear to overlap (both cover the
  VAR-idx / SUBST-idx / level-max threshold layers), so the
  baseline may be overstated by up to ~512 and the floor by
  the same.
- **Analytic entries are cost models of inline code, not
  stored matrices.** Their floor share is coverage-measured,
  not code-pruned — except eta, catch resumptions, and the
  gating, which were code-pruned (eta and catch resumptions
  genuinely, gating vacuously).
- **Eta truncation gating (2,283) is a coarse analytic count**
  (ctrl stack // 64).

## Files

- `still_checker_dt_prop.py` — the checker (this run).
- `still-checker-dt-prop-result.json` — floor, twins, batch
  confirm, per-entry results, coverage, caveats.
- `still-checker-dt-prop-map.json` — per-entry prune ledger
  (also the resume file for the entry sweep).
- `STILL-CHECKER-DT-PROP.md` — this file.
