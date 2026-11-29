# Prop weights kernel — build log

Build per `prop-weights-kernel-design.md` §7. Authorizes: Zack, 2026-11-28
~13:41 PT. OQ3: direct defeq-with-ty entry ADDED (Zack's call, 2026-11-28
~15:13 PT — reversed the earlier "leave it out" decision; the defeq entry
in both machines gains an optional `ty` input mirroring kernel_dt
defeq(ctx, t, u, ty=None); bar 71 → 72 with the direct form added).
No push, no zip regen, no fold — fold is Zack's call after verification.

## Step 0 — baseline (pre-build state, verified before any edit)

- `python3 weights_kernel_dt.py` → RefMachine 41/41.
- `python3 test_kernel_dt_prop.py` → 29/29.
- `python3 matrix_machine_dt.py` → lockstep 41/41 (exit 0; run
  proc_b1d0529286c7, ~92 s).

## Step 1 — RefMachine extension (design §1) — DONE 2026-11-28

Bar: RefMachine alone matches kernel_dt.py verdicts + failure paths on
the 72-case bar (41 old + 31 new Prop cases, incl. the OQ3 direct form)
before the MatrixMachine is touched. Falsification: F1–F4 (§4) checked
against the RefMachine.

Result: **RefMachine 72/72, exit 0.** Measured maxima: ctrl=14 reg=18
ctx=9 wstack=7 steps=1344 (baseline was ctrl=14 reg=16 ctx=8 wstack=7
steps=1050). F1–F4 all pass (direct form True, App threading True,
App control False, untyped False, verdict-level accept, impredicative
Pi infers Prop, predicative control infers Type 1, False ≢ True False,
Rec into Prop accepts with rung-2 regressions still rejecting).

Changes (all in `weights_kernel_dt.py`; backup at
`/tmp/weights_kernel_dt.py.pre-prop.bak`):
- [x] PROP kind + ("prop",) encoding (kdt_to_db, named_to_debruijn,
      debruijn_to_named, encode_db, decode_tree, tree_depth_db,
      subtree_depth, count_nodes, _walk_copy/_walk_subst leaf sets)
- [x] _step_infer PROP → TYPE(0)
- [x] Sort checks accept Prop (§1.2, four sites + _ret_pi_dom_w)
- [x] Impredicative Pi levels (§1.3): _ret_pi_dom_w s1 = -1 for PROP;
      _ret_pi_body_w split (PROP → PROP node; TYPE → TYPE(max(s1, j)))
- [x] cmp_ty + CMP_TY flow (§1.4, §1.5), incl. CMP_TY_W catch (§1.5/§1.7:
      design names CMP_TY; CMP_TY_W is the same check's whnf
      continuation, so it shares the resumption — §1.5 says "infer or
      whnf ... falls back to structural comparison")
- [x] Four threading sites (§1.6): App (CMP_APP_TY), eta (CMP_ETA_D r4
      cod + second COPY item into CMP_ETA_B r2), Rec base
      (CMP_REC_B_BUILD), Rec step (CMP_REC_S_BUILD)
- [x] Two new catches (§1.7): CMP_TY/CMP_TY_W → resume CMP_W_L;
      CMP_APP_TY/CMP_APP_TY_W → resume CMP_APP_L untyped; topmost wins
- [x] build_cases: 31 new Prop cases (15 check-accept, 3 check-reject,
      5 infer-reject, 2 infer-accept [new accept form], 6 defeq incl.
      the OQ3 direct form with ty=T_AA) → 72
- [x] RefMachine-only harness vs kernel_dt on 72 cases

Findings from Step 1 (all fixed in the RefMachine; carry into Step 2):
- **F1 — design-text correction (§1.6 site 1):** the design says the
  APP_APP branch sets "focus = lw" for the CMP_APP_TY infer, but lw is
  the whole App — inferring it gives its codomain (T0), not the Pi,
  so App threading returned False. The design's own parenthetical says
  "(infer the left func's type...)" and kernel_dt.py's App branch
  infers `t_w.func`. Fix: focus = left child of lw (the func). With
  it, F1's App threading, verdict-level, and direct forms all pass.
  The design's §1.6 site-1 line should read "focus = left child of lw".
- **Liveness gap (pre-existing, exposed by the threaded flow):**
  `_live_regs` did not cover the popped frame's refs held in the
  running handler's locals. `eta through check` crashed with COPY hit
  EMPTY: the Lam (reg 7) and the neutral (reg 11) were freed by a sweep
  during `_ret_cmp_eta_d`'s allocs, while only the popped CMP_ETA_D
  frame referenced them. Fix: `_handler_fr` set in `_step_return`
  during dispatch, included in `_live_regs`. The MatrixMachine's
  liveness must be checked for the same gap in Step 2.
- **POOL_SIZE 16 → 18:** peak live is 17 (`stuck Rec is itself`, the
  Rec step-type infer inside a CMP_TY); pool 17 also passes the bar but
  carries zero margin at the peak, so 18 keeps the rung-2 convention
  (pool = peak live + 1). Propagates to the MatrixMachine: N_SRC 18→20,
  DEST_DIM 17→19, FREE_STACK_DIM 256→324, FREE_DEPTH_DIM 17→19. The
  design's §2.4 count prediction assumed pool 16 — re-derive in Step 4.
- **MAX_CTX 8 → 9:** `eta through check` reaches ctx 9 (the CMP_TY
  infer of a Pi pushes one more ctx entry than the old untyped path).
  The design said MAX_CTX unchanged — measurement says otherwise.
- **OQ1 answered:** ctrl depth does NOT grow past 14 (max ctrl=14,
  same as baseline). Steps max 1050 → 1344; wstack max unchanged at 7.
- **Eta Prop-fire untested by the bar:** no bar case has an eta
  comparison whose codomain is a Prop, so the CMP_TY fire path through
  eta is exercised only in its not-Prop resumption. Not a failure —
  the design's F1 doesn't require it — but a coverage gap to note.
- The kernel's eta branch threads `subst(codomain, var, z)`; the
  machine's plain COPY of the codomain is its de Bruijn equivalent
  (Var 0 already means the fresh binder) — no contradiction, and the
  eta cases pass.

## Step 2 — MatrixMachine extension (design §2)

Bar: dimensions and actions per §2.1–§2.3; W_CTRL 165×127. Plus the
Step-1 measured bound changes: POOL_SIZE 18 (N_SRC 20, DEST_DIM 19,
FREE_STACK_DIM 324, FREE_DEPTH_DIM 19), MAX_CTX 9, and the handler-frame
liveness question — check whether the MatrixMachine's allocation has
the same popped-frame gap and mirror the fix if so.

Re-derivation (2026-11-28, before editing): the design's W_CTRL
165×127 does NOT survive re-derivation from the record. (1) FEATURE_DIM:
old 156 = mode 8 + 4 kind groups ×12 + topkind 53 + the rest; the new
kinds add +4 (four groups 12→13), topkind adds +6 (53→59), the new
bits add +5 — so the design-dimension FEATURE_DIM is 171, not 165;
the design's §2.2 "+4 from the kind groups, +5 below" forgot the
topkind growth. With the Step-1 measured MAX_CTX 9 (ctxdepth 9→10,
+1) and a sixth new bit (below), FEATURE_DIM = 173. (2) N_ACTIONS:
the design counts 11 new; the CMP_W_R PROP_PROP pair case needs its
own dispatch action (each MatrixMachine branch is a control-matrix
action), a 12th — N_ACTIONS = 128. (3) The five new bits in §2.2 do
not include rkind_not_prop, but ret_cmp_ty_w_notprop fires on
"rkind != PROP" and no existing-or-listed bit expresses that — a
sixth bit is required. (4) ret_pi_body_w_err must also switch to
rkind_not_sort (§2.1 lists only four _w_err pairs); otherwise it
would fire alongside ret_pi_body_w_ok_prop on a Prop codomain.
Corrected bar: W_CTRL 173×128, N_ACTIONS 128, FEATURE_DIM 173.
Falsification: if the module fails to import, W_CTRL is not
173×128, an action method is missing, or a req group/index is
invalid, the step fails and stops. Functional verification is
Step 3 (lockstep); Step 2's own check is import + shape + table
consistency + count measurement.

Result (2026-11-28): DONE. Module imports clean; FEATURE_DIM 173,
N_ACTIONS 128, W_CTRL 173×128; action table consistent (every method
exists, every req valid, no orphan handlers: 128 defined = 128 in
specs). Dimensions: N_FRAME_KINDS 59, FRAME_DIM 10,437, N_SRC 20,
RES_SEL_DIM 21, DEST_DIM 19, POOL_SIZE 18, MAX_CTX 9, WALK_DIM 6,227,
FREE_STACK_DIM 324, FREE_DEPTH_DIM 19. Count at import: 1,487,756.
One bug found and fixed during the step (not a bar failure): the
ty_sel add in _live_bits used the old unbounded add_sel, so a
none ty_sel (index N_SRC=20) indexed live[18] out of bounds on the
first sweep. Fix: add_sel now bounds-checks 2 <= sel < 2+POOL_SIZE
(the register range); this also hardens res_sel/fsel/asel. Backup:
/tmp/matrix_machine_dt.py.pre-prop.bak. Edit scripts:
/tmp/apply_step2.py (41 replacements), /tmp/apply_step2b.py (38).

## Step 3 — Lockstep 72/72

Bar: verdict + failure-path + canonical snapshot, every step.

Result (2026-11-28): DONE, 72/72 passed, exit 0
(/tmp/lockstep72.log). Check 45 + infer 13 + defeq 14. Measured
maxima identical to the RefMachine's Step 1: ctrl=14, reg=18, ctx=9,
wstack=7, steps=1344. F1–F4 all pass in the lockstep: F1 — App
threading f p ≡ f q True, App control f p ≢ g q False, untyped pair
False, verdict-level accept, and the OQ3 direct form (irrelevance at
A → A → A, ty threaded directly) True; F2 — P -> P : Prop and
Π A:Type 0. (A -> False) -> False : Prop (impredicative Pi infers
PROP); F3 — False ≢ True; F4 — Rec into Prop accepts. The log's
leading 20/20, 21/21, 29/29 sections are the kernel_dt suites
re-running as a side effect of build_cases() importing the test
modules (pre-existing, not introduced here).

## Step 4 — Count vs §2.4 prediction (~1,380,876)

Bar: entry by entry; a miss beyond the stated error bar is a finding.
Note: the §2.4 prediction assumed POOL_SIZE 16 / N_SRC 18 / MAX_CTX 8;
Step 1 measured POOL_SIZE 18 / N_SRC 20 / MAX_CTX 9, so the prediction
must be re-derived for those dimensions before comparing.

Result (2026-11-28): DONE. The §2.4 prediction (1,380,876) is
superseded — it assumed pool 16. Re-derived prediction for the
measured dimensions (POOL_SIZE 18, N_SRC 20, MAX_CTX 9, FRAME_DIM
10,437, W_CTRL 173×128): 1,487,756. Measured: 1,487,756. EXACT match,
every entry:
- register-file gating 921,150 (= 18×2047×25); ctrl shifts 135,681 ×2
  (= 13×10,437); node-write 102,350 (= 2×2047×25); node-read slot
  extraction 51,175 (= 2047×25); wstack shifts 37,362 ×2 (= 6×6,227);
  ctx shifts 16,544 ×2 (= 8×2,068 — MAX_CTX 9, not the design's 8);
  frame write routing 10,437; walk-item routing 6,227; ctx slot
  routing 2,068; ptr perms 2,046/1,023/1,023/511/255/255; node-read
  sel mux 500 (= 20×25); free-stack 36 (= 2×18); liveness OR 1,908
  (= 18×106, _N_SEL_FIELDS 105 = 103 + MAX_CTX +1 + ty_sel +1);
  fail-path 1,428 (= 59×14 + 98 + 504); eta catch 2,341 (= 56 + 2,283
  + 2 for the two new rules); catch resumptions 2,500 (design
  estimate, ±1,000); comparison bits 512 (unchanged, disclosed soft);
  derived-bit layers 363 (= 80+45+4+3+4+3+12+130+4+3+45+24+6:
  var outer 8×10, threshold 44+1, level max 20+4, six new bits);
  W_CTRL + bias 474 (= 346 req ones + 128 biases).
The design's §2.4 table is therefore confirmed in structure and
re-derived in value; the +106,880 over 1,380,876 is accounted for by
the dimension growth (register-file gating alone +101,950) and the
design-count corrections (PROP_PROP action, rkind_not_prop bit,
ctxdepth). No entry misses its prediction.

## Step 5 — Independent check (package file, never /tmp)

Bar: hand-derived W_CTRL rows for the 11 new actions + split; s1 shift;
strict one-hot validation; count reproduction; sealed-file hashes.

Result (2026-11-28): DONE, exit 0. Package file
`independent_check_prop.py` (NOT /tmp). All six checks PASS:
(A) fresh lockstep 72 cases with my own snapshot/decode (not
run_lockstep/decode) and strict one-hot validation every step;
(B) 23 hand-derived W_CTRL rows (12 new actions + split type half +
10 modified) match the built matrix column and bias exactly;
(C) s1 shift: P -> P : Prop stores s1 = 0, predicative control
stores s1 = 2; (D) count reproduction from the dimensions = 1,487,756;
(E) sealed-file hashes recorded (kernel_dt.py v0.3 ce1650c9c61f — the
new v0.3 baseline; the rung-2 seal's 2cf4156b is the v0.2 baseline,
superseded by the rung-3 extension, not a change by this build;
kernel_dt.py mtime Nov 26 10:41 predates the Nov 28 build);
(F) RefMachine vs kernel_dt directly, 72/72.
Two test errors found and fixed in the harness (not the machines):
the s1=0 case is "P -> P : Prop", not the "impredicative Pi infers
Prop" infer case (its domain is Type 0, s1=2 — the impredicative-ness
is its Prop codomain); and the frame-ref ptr is all-zero (not a
one-hot) when the ref is None. Also recorded: the MatrixMachine's
walk actions write kind-only nodes for LAM/PI/APP/SUCC/REC and
kind+idx for VAR (level absent = 0 by the decode's argmax) — the
validation checks level/idx as 0-or-1 on their own terms.
Hashes (SHA-256, first 12 hex): kernel_dt.py ce1650c9c61f,
weights_kernel_dt.py 332eafc4ee58, matrix_machine_dt.py 05cbc0f17f1d,
test_kernel_dt.py a21afd3ed343, test_kernel_dt_nat.py d40968722040,
test_kernel_dt_prop.py 067f96759965, RULES_DT.md 2247a1fb0169,
WEIGHTS.md dc29dda6a7c8, prop-weights-kernel-design.md 1b59e596c8a2,
independent_check_prop.py a32bb9f39789.

## Step 6 — Still floor, both layers, 72-case bar

Bar: Layer 0 and Layer 1 reported together, never one alone.

Result (2026-11-28/29): DONE. Script `still_checker_dt_prop.py`
(copied from `still_checker_dt.py`, updated for the 72-case bar and
the new registry; the rung-1/2 script and results untouched).
Baseline 1,487,756; coverage floor 49,971; batch confirm HOLD
(lockstep); three holds at lockstep — gating (vacuous, as before),
eta (genuine), and the new catch resumptions (genuine, never-fired,
design §1.7 confirmed). Twins: same three pairs, sharing saves 1,719.
Layer 1 (as shipped): 49,963 pruning-only (3.36%), 48,244 shared
(3.24%). Layer 0 (machine proper): 6,897 pruning-only (0.46%),
5,178 shared (0.35%). Gating read 43,066 (was 43,039). Design §3.5
predictions confirmed: CMP_TY_W notprop fired 29× vs prop 3×;
115/128 actions fire. Result: `still-checker-dt-prop-result.json`,
ledger `still-checker-dt-prop-map.json`, write-up
`STILL-CHECKER-DT-PROP.md`. Two script fixes during the run (not
machine bugs): `_case_verdict` assumed all infer cases reject
(the Prop bar has 2 infer-accepts); `_run_one` did not pass the
defeq `ty` (the OQ3 direct form).

## Step 7 — Report (no fold)

DONE 2026-11-29. All seven steps pass. No fold, no push, no zip
regeneration, no design-doc modification. Reported to the parent
agent with the measured numbers, the lockstep result, and the
findings below.
