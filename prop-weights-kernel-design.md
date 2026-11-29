# Prop weights kernel — design

**Status:** design only. No kernel built, no package file modified, no repo touched, nothing pushed.
**Author:** Quine (subagent design pass), 2026-11-28.
**Authorizes:** Zack, 2026-11-28 ~13:41 PT — "same as before, but always slightly better, because we have more experience."

This extends the rungs 1–2 weights kernel (RefMachine + MatrixMachine, lockstep
41/41, 1,338,752 nonzero params) to rung 3 (Prop): one new sort, an impredicative
Pi rule, and proof irrelevance threaded through defeq. The plain kernel (v0.3)
is sealed; this design is the weights half, the part the rung-3 fold is waiting
on (fold HELD 2026-11-28 until this kernel and its Still floor are done).

## 0. Grounding — what the current machine is

Every factual claim about the current machine cites its file. Line numbers are
from the package as read 2026-11-28.

- **Plain kernel v0.3** — `kernel_dt.py`. `Prop` class (line 151): "Prop — the
  sort of propositions. Prop : Type 0." `_level_of_sort` (line 369): "Prop counts
  as level −1 (below every Type); Type i as i." `_rec_step_type` (line 381):
  shared by infer's Rec rule and defeq's Rec case. `defeq` (line 582): the
  irrelevance short-circuit at the top, before any whnf; the four threading
  sites named in the module docstring (lines 557–580): "Threading sites: App
  (the function's Pi type for the funcs, its domain for the args), the
  eta-expanded body (the Pi's codomain), the recursor's base (P Zero) and step
  (the step Pi). Everywhere else no type is passed and comparison is
  structural."
- **RefMachine** — `weights_kernel_dt.py`. De Bruijn machine mirroring
  `kernel_dt.py`. Frames are 7-tuples `(kind, r1, r2, r3, r4, s1, s2)`
  (e.g. `REC_M_D` carries the motive type in `fr[4]`); the machine has a
  `res` register, a `dest` register, a ctx stack (innermost first), a control
  stack (slot 0 = top), and a walk stack. `kdt_to_db` converts class terms to
  de Bruijn tuples; `encode_db` writes them into the tree pool.
  `build_cases` (line 1905) declares the bar: 27 check + 6 infer + 8 defeq
  = **41 cases**.
- **MatrixMachine** — `matrix_machine_dt.py`. One control matrix `W_CTRL`
  (**156 features × 116 actions**), a flat register file (16 registers ×
  2047 slots × 24 dims), a register-file gating matrix, shift matrices for
  ctx/ctrl, and an analytic registry of 26 entries totalling **1,338,752**
  nonzero params (`MATRIX_MACHINE_STATUS.md` lines 79–89, 297). Lockstep
  **41/41** vs the RefMachine. `N_KINDS = 12`, `SLOT_DIM = 24`,
  `N_FRAME_KINDS = 53`, `FRAME_DIM = 10,417`, `MAX_CTRL = 14`,
  `MAX_CTX = 8`, `MAX_WSTACK = 7`, `N_SRC = 18` (2 + POOL_SIZE 16),
  `RES_SEL_DIM = 19` (N_SRC + 1, none = 18).
- **Still floor** — `STILL-CHECKER-DT.md`, `MATRIX_MACHINE_STATUS.md` lines
  314–327. **Both layers always reported together, never one alone:**
  Layer 0 (machine proper, `__init__` ctx writes excluded) **4,648 shared /
  6,157 pruning-only**; Layer 1 (as shipped) **47,687 shared / 49,196
  pruning-only**. The boundary is the `__init__` ctx writes (direct
  assignment, bypassing the write path). The count is soft by ~400–500
  (~0.04%): two analytic registry entries disclosed, never tightened —
  `"comparison bits (idx/depth/level)" 512` (a bare literal, likely over by
  ~300–500) and `"control derived-bit threshold layers" 337` (itemized, but
  its `w_gt` component is written `"~130"`, likely over by ~40–100).

The two lockstep-caught bugs from the rungs 1–2 build, for §5:

- **Bug 1:** `CMP_W_R` must read the whnf'd right side from `res`, not from
  the frame's `r2` (which holds the pre-whnf right). Caught at step 15 of an
  eta case; fixed in all nine `CMP_W_R` actions.
- **Bug 2:** `N_SRC` was 10 where the encoding needs 18 (`sel` encoding); a
  truncated one-hot decoded to all-zero and the lockstep's canonical snapshot
  comparison caught the state mismatch. Fixed 10 → 18.

## 1. RefMachine extension

### 1.1 PROP kind

- `KINDS` gains `"PROP"` (12 → 13). `PROP` is a **leaf** kind, like `NAT` and
  `ZERO`: a single node, level 0 by convention, idx 0.
- `kdt_to_db` gains a `Prop` case returning `("prop",)`, mirroring
  `("nat",)` / `("zero",)`. `encode_db` gains a `("prop",)` case writing a
  `PROP` node, same shape as the `NAT` case.
- `_walk_copy` / `_walk_subst` leaf set `("TYPE", "NAT", "ZERO")` becomes
  `("TYPE", "PROP", "NAT", "ZERO")`. A `PROP` node inside a copied or
  substituted tree is a one-node leaf; no children, no binder, no shift.
- `fkind_bad` (`EMPTY`, `REC3`, `REC2`) does not gain `PROP`. WHNF's
  `fkind_not_app_rec` already covers `PROP` (it is neither `APP` nor `REC`),
  so a `PROP` focus whnf-copies like any other non-redex head.
- **INFER gains `PROP`:** `infer(Prop) = Type 0` (`kernel_dt.py`, `Prop :
  Type 0`). New action `inf_prop` (§2.1). This is the only new INFER rule;
  every other infer rule is unchanged.

### 1.2 Sort checks accept Prop

Four places require "the thing's type is a sort" and currently accept only
`TYPE`. Each becomes "PROP or TYPE" (`kernel_dt.py` `_sort_of_type`: a sort
is `Prop` or `Type i`):

| Site | Current | New |
|---|---|---|
| `_ret_entry_valid_w` (entry type) | kind == TYPE | kind in (PROP, TYPE) |
| `_ret_lam_ty_w` (binder type) | kind == TYPE | kind in (PROP, TYPE) |
| `_ret_pi_dom_w` (domain sort) | kind == TYPE, s1 = level | kind in (PROP, TYPE); s1 = −1 if PROP else level (§1.3) |
| `_ret_rec_m_c` (motive codomain sort) | kind == TYPE | kind in (PROP, TYPE) |

The error side of each (`not-a-type`) fires exactly when the whnf'd kind is
neither. No other check changes: `PI_BODY_W`'s codomain check is §1.3, not
this table.

### 1.3 Impredicative Pi levels — the s1 shift

`kernel_dt.py` `_level_of_sort`: Prop counts as level **−1**. The Pi rule
(`RULES_DT.md` §3, kernel v0.3):

- Codomain `Prop` → the Pi **is a Prop**, whatever the domain. (Impredicative.)
- Codomain `Type j`, domain level `i` (with a Prop domain counting as −1) →
  the Pi is `Type (max(i, j))`. (Predicative, max rule unchanged.)

**RefMachine** (Python ints, so −1 is representable directly):

- `_ret_pi_dom_w`: after whnf, `i = -1 if kind == "PROP" else level`, and the
  `PI_BODY` frame carries `s1 = i` (unchanged shape, new value range −1..3).
- `_ret_pi_body_w`: after whnf of the codomain,
  - kind == `PROP` → write a `PROP` node into dest, return.
  - kind == `TYPE` → `j = level`; write `TYPE(max(s1, j))`, return.
  - else → error `not-a-type` (unchanged).

**MatrixMachine** (one-hot `s1`, so −1 needs an encoding — see §2.3): `s1`
stores **level + 1**, i.e. 0 = Prop domain (level −1), 1..4 = Type 0..3.
`_act_ret_pi_dom_w_ok` writes `s1 = 0` for a Prop domain, `s1 = level + 1`
for a Type domain. `_act_ret_pi_body_w_ok_type` computes
`max(fr[5] - 1, j)`. The shift is confined to exactly those two actions;
no other reader of `PI_BODY`'s `s1` exists.

### 1.4 The threaded-type register (`cmp_ty`)

The machine needs one new piece of state: the common type threaded into a
comparison, or none. `kernel_dt.py` `defeq(ctx, t, u, ty=None)` — `ty` is
`None` everywhere except the four threading sites (§1.6).

- **RefMachine:** `self.cmp_ty = None`, a ref `(sel, ptr)` or `None`. Set by
  a threading site immediately before entering `COMPARE` mode; **consumed
  (cleared) at `_step_compare` entry** — by the time any `CMP_W_R` action
  fires, `cmp_ty` is already `None`, so no `CMP_W_R` action needs a
  `ty_not_set` requirement (this is a deliberate consequence of
  entry-time consumption; see §1.5).
- **MatrixMachine:** `ty_sel` (19-dim one-hot, none = 18) + `ty_ptr`
  (2047-dim one-hot). Same consume-at-entry rule, in `cmp_start` /
  `cmp_start_ty` (§2.1).
- `cmp_ty` is part of the **canonical snapshot** (`ref_snapshot` /
  `decode`): the lockstep compares it like any other state. It is added to
  `_live_regs` (both machines): the register it points at must not be
  reallocated while a comparison is in flight — the same liveness rule that
  already protects frame refs, and the reason the `CMP_APP_L` frame's
  carried domain ref (§1.6) survives the funcs comparison.
- **Fire condition, exact** (`kernel_dt.py` lines 582–594): at `COMPARE`
  entry, if `cmp_ty` is set, infer it and whnf the result; fire (return
  `True` for the whole comparison) **iff the whnf'd result is `Prop`**.
  Never fire when the type is the sort `Prop` itself: `Prop : Type 0`, so
  inferring `Prop` gives `Type 0`, not `Prop` — propositions are compared
  **structurally** (`Prop` vs `Prop` → `True`, `False` vs `True` →
  `False`). This is the sharp edge of the design and the falsifier in §4.

### 1.5 The COMPARE-entry type check (CMP_TY)

`kernel_dt.py` runs the irrelevance check **before** `whnf(t)` / `whnf(u)`.
The machine places it at `COMPARE` entry, before `CMP_W_L` — faithful
placement, and it avoids the whole class of "which whnf result is in `res`"
bugs (§5, bug 1's analog), because at entry nothing has been whnf'd yet.

New frames (RefMachine 7-tuples; MatrixMachine 4-ref frames):

| Frame | Refs (r1..r4) | Purpose |
|---|---|---|
| `CMP_TY` | l, r, ty, — | Infer the threaded type's type. |
| `CMP_TY_W` | l, r, —, — | Whnf the inferred sort. |

Flow:

- `_step_compare` / `cmp_start`: if `cmp_ty` is set, push `CMP_TY`
  `[focus, aux, cmp_ty]`, set focus = `cmp_ty`, mode = `INFER`, clear
  `cmp_ty`. (New action `cmp_start_ty`; the existing `cmp_start` gains the
  `ty_not_set` requirement and is otherwise unchanged.)
- `_ret_cmp_ty`: pop `CMP_TY`, push `CMP_TY_W` `[l, r]`, focus = `res`
  (the inferred sort), mode = `WHNF`.
- `_ret_cmp_ty_w`:
  - res kind == `PROP` → `_return(res_bool=True)` for the whole comparison.
  - else → push `CMP_W_L` `[l, r]` (the **pre-whnf** refs carried in the
    frame, read verbatim — never `res`, which at this point holds the whnf'd
    sort), focus = `l`, mode = `WHNF`. The comparison proceeds structurally,
    exactly as if no type had been threaded.
- If `cmp_ty` is not set, `cmp_start` proceeds as now (`CMP_W_L`).

Failure inside the type check: infer or whnf of the threaded type raising a
non-fuel `CheckError` falls back to structural comparison
(`kernel_dt.py`: `except CheckError: ty_ty = None`, fuel still raises).
This is a **catch** (§1.7), not an error: the `CMP_TY` catch resumes at
`CMP_W_L` with the carried `(l, r)`.

### 1.6 The four threading sites

`kernel_dt.py` docstring (lines 557–580) names exactly four sites. Each
below states the RefMachine change and the MatrixMachine action change.
**Lam–Lam bodies and Pi domains pass `None`** (kernel, unchanged): the
`CMP_W_R` `LAM_LAM` and `PI_PI` branches enter their sub-comparisons with
no type set, exactly as now. `Succ` preds, motive, and target pass `None`.

**Site 1 — App** (`kernel_dt.py` App case): infer the function's type; if it
whnf's to a Pi, the funcs share that Pi type and the args share its domain;
on infer failure, fall back to untyped structural comparison.

- `_ret_cmp_w_r`, `APP_APP` branch, currently pushes `CMP_APP_L` and
  compares funcs directly. New: push `CMP_APP_TY` `[lw, rw]`, focus = `lw`,
  mode = `INFER` (infer the left func's type, in the comparison's current
  ctx — the funcs are compared under that ctx, so the infer is too).
- `_ret_cmp_app_ty`: pop `CMP_APP_TY`, push `CMP_APP_TY_W` `[lw, rw]`,
  focus = `res`, mode = `WHNF`.
- `_ret_cmp_app_ty_w`:
  - res kind == `PI` → push `CMP_APP_L` `[lw, rw, dom_ref, None]` where
    `dom_ref` is the **left child of the whnf'd Pi in `res`**; set
    `cmp_ty = (res_sel, res_ptr)` (the whole Pi); focus/aux = funcs,
    mode = `COMPARE`.
  - else → push `CMP_APP_L` `[lw, rw, None, None]`; `cmp_ty` stays `None`;
    focus/aux = funcs, mode = `COMPARE`.
- `_ret_cmp_app_l` (unchanged shape, one added line): when entering the
  args comparison, set `cmp_ty` to the domain ref carried in the popped
  `CMP_APP_L` frame's `r3` (`None` if the func type was not a Pi). The
  domain ref survives the funcs comparison because frame refs are live
  (§1.4) — the same pattern as `REC_M_D` carrying the motive type in
  `fr[4]`.

**Site 2 — eta body** (`kernel_dt.py` eta branch): `body_ty =
subst(other_ty.body, other_ty.var, Var(z))` — the Pi codomain with `z`
substituted in.

- `_ret_cmp_eta_w` gains one carried ref: the `CMP_ETA_D` frame becomes
  `[lam, neutral, dom, cod]` where `cod` is the **right child of the whnf'd
  Pi in `res`** (available at `CMP_ETA_W` time, before the domain comparison
  clobbers `res`). This is the frame's `r4`, currently unused.
- `_ret_cmp_eta_d` builds the eta-expanded `App(neutral, Var 0)` via its
  existing walk, and **adds a second COPY item to the same walk**: copy the
  codomain tree into a fresh register. That register is `body_ty`.
  The `CMP_ETA_B` frame becomes `[lam_body_ref, body_ty_ref, None, None]`
  (`r2` currently unused).
- `_ret_cmp_eta_b`: when entering the bodies comparison, set `cmp_ty` to
  the body-type ref carried in the popped `CMP_ETA_B` frame's `r2`.
- **The body type needs no substitution walk.** Derivation (falsifiable,
  §5): the codomain tree is indexed relative to the Pi's context, binder at
  index 0. The bodies comparison runs with `z` pushed at index 0, so a
  codomain variable at index `i` refers to the outer entry that was at
  pre-push index `i − 1` — which, after the push, sits at index `i`. Index
  `i` maps to index `i`; the binder (index 0) maps to `z` (index 0). The
  binder's removal and the fresh binder's push cancel exactly, so
  `body_ty` is a plain `COPY` of the codomain, shift 0, cutoff 0. If this
  derivation is wrong, the verdict-level check case (§4) diverges — the
  lockstep is the falsifier, not the derivation.

**Site 3 — Rec base** (`kernel_dt.py` Rec case): `ty = App(motive, Zero())`.

- `_ret_cmp_rec_m` (after the motive comparison succeeds) currently pushes
  `CMP_REC_B` directly. New: start a walk building `App(motive, Zero)` —
  write the `APP` node, `ZERO` right child, `COPY` the motive into the left
  child — the same construction `_ret_rec_m_c` already performs for the
  base check, only the resumption differs. New frame `CMP_REC_B_BUILD`
  `[lw, rw, motive, None]`.
- `_ret_cmp_rec_b_build` (walk done): push `CMP_REC_B`
  `[lw, rw, app_ref, None]` where `app_ref` is the built tree; set
  `cmp_ty = app_ref`; focus/aux = bases, mode = `COMPARE`.

**Site 4 — Rec step** (`kernel_dt.py` Rec case): `ty =
_rec_step_type(motive, ctx)` — `Π n:Nat. P n → P (Succ n)`.

- `_ret_cmp_rec_b` (after the base comparison succeeds) currently pushes
  `CMP_REC_S` directly. New: start a walk building the step Pi — the same
  skeleton + two `COPY` items (motive twice, shifts 1 and 2) that
  `_ret_rec_base` already performs for the step check, only the resumption
  differs. New frame `CMP_REC_S_BUILD` `[lw, rw, motive, None]`.
- `_ret_cmp_rec_s_build` (walk done): push `CMP_REC_S`
  `[lw, rw, step_ref, None]`; set `cmp_ty = step_ref`; focus/aux = steps,
  mode = `COMPARE`.

The motive and target comparisons stay unthreaded (their types are Pis /
`Nat`, never propositions — kernel comment).

### 1.7 Error catches: two new rules, one scan

The existing eta catch (`_try_catch_error`, `matrix_machine_dt.py` lines
814–855; RefMachine equivalent) fires on a non-fuel error while a `CMP_ETA`
frame is on the stack: truncate the ctrl stack to just below the `CMP_W_R`
under it, return `False`. Its scope is the neutral's type infer/whnf in the
eta branch (`kernel_dt.py`: infer failure there returns `False`).

Two new catch rules, same scan, different resumptions — all three are
"infer a type, fall back", and the resumption is what kernel_dt does at
each site:

| Catchable frame | Kernel fallback | Machine resumption |
|---|---|---|
| `CMP_ETA` | eta branch infer failure → `False` | existing: truncate below its `CMP_W_R`, mode `RETURN`, `res_bool=False` |
| `CMP_TY` | entry type-check infer/whnf failure → `ty_ty = None`, structural | truncate below the `CMP_TY` frame, push `CMP_W_L` with the frame's carried `(l, r)`, focus = `l`, mode = `WHNF` |
| `CMP_APP_TY` | App func-type infer failure → untyped structural | truncate below the `CMP_APP_TY` frame, push `CMP_APP_L` `[lw, rw, None, None]`, focus/aux = funcs, mode = `COMPARE`, `cmp_ty=None` |

Priority: scan the ctrl stack top-down; the **topmost** (most recent)
catchable frame wins. This is the kernel-faithful order: an infer failure
inside an eta body comparison hits the `CMP_TY` catch (resume untyped)
before it could reach the `CMP_ETA` catch (return `False`), because in
kernel_dt the body comparison's own type-check failure falls back to
structural and never raises to the eta branch. Fuel errors are never caught
(any rule), same as now.

Expected firing in the bar: **never**. Every threaded type in the 71-case
bar (§3.1) is well-typed, so the infer/whnf in `CMP_TY` / `CMP_APP_TY`
succeeds. The catches are specified for kernel-faithfulness (the machine
must match kernel_dt on ill-typed terms, not just on the bar), verified by
code review and by the independent check's hand-derived actions (§3.3), and
measured by the Still as never-fired — a confirmation, not a surprise. (The
eta catch, by contrast, does fire in the bar: its hold is genuine.)

## 2. MatrixMachine extension

### 2.1 New and changed actions

11 new actions; 1 split; 7 modified. `N_ACTIONS` 116 → **127**.

| Action | Fires when | Does |
|---|---|---|
| `inf_prop` (new) | mode `INFER`, `fkind == PROP` | dest ← `TYPE(0)` node; return |
| `ret_pi_body_w_ok_prop` (new, split) | mode `RETURN`, frame `PI_BODY_W`, `rkind == PROP` | dest ← `PROP` node; return |
| `ret_pi_body_w_ok_type` (new, split — the old `ret_pi_body_w_ok`, renamed) | mode `RETURN`, frame `PI_BODY_W`, `rkind == TYPE` | dest ← `TYPE(max(fr[5] − 1, j))`, `j` = codomain level; return |
| `cmp_start_ty` (new) | mode `COMPARE`, `ty_set` | push `CMP_TY` `[focus, aux, ty]`; focus ← ty; mode `INFER`; clear `ty` |
| `ret_cmp_ty` (new) | mode `RETURN`, frame `CMP_TY` | push `CMP_TY_W` `[l, r]`; focus ← `res`; mode `WHNF` |
| `ret_cmp_ty_w_prop` (new) | mode `RETURN`, frame `CMP_TY_W`, `rkind == PROP` | return `True` for the whole comparison |
| `ret_cmp_ty_w_notprop` (new) | mode `RETURN`, frame `CMP_TY_W`, `rkind != PROP` | push `CMP_W_L` `[l, r]` (frame-carried, pre-whnf); focus ← `l`; mode `WHNF` |
| `ret_cmp_app_ty` (new) | mode `RETURN`, frame `CMP_APP_TY` | push `CMP_APP_TY_W` `[lw, rw]`; focus ← `res`; mode `WHNF` |
| `ret_cmp_app_ty_w_pi` (new) | mode `RETURN`, frame `CMP_APP_TY_W`, `rkind == PI` | push `CMP_APP_L` `[lw, rw, dom_ref]`; `cmp_ty` ← Pi ref in `res`; focus/aux ← funcs; mode `COMPARE` |
| `ret_cmp_app_ty_w_notpi` (new) | mode `RETURN`, frame `CMP_APP_TY_W`, `rkind != PI` | push `CMP_APP_L` `[lw, rw, None]`; `cmp_ty` stays `None`; focus/aux ← funcs; mode `COMPARE` |
| `ret_cmp_rec_b_build` (new) | walk done, frame `CMP_REC_B_BUILD` | push `CMP_REC_B` `[lw, rw, app_ref]`; `cmp_ty` ← `app_ref`; focus/aux ← bases; mode `COMPARE` |
| `ret_cmp_rec_s_build` (new) | walk done, frame `CMP_REC_S_BUILD` | push `CMP_REC_S` `[lw, rw, step_ref]`; `cmp_ty` ← `step_ref`; focus/aux ← steps; mode `COMPARE` |

Modified (no new action):

| Action | Change |
|---|---|
| `cmp_start` | gains `ty_not_set` requirement; otherwise unchanged |
| `ret_entry_valid_w_ok`, `ret_lam_ty_w_ok`, `ret_pi_dom_w_ok`, `ret_rec_m_c_ok` | requirement `rkind_is_type` → `rkind_is_sort` |
| `ret_entry_valid_w_err`, `ret_lam_ty_w_err`, `ret_pi_dom_w_err`, `ret_rec_m_c_err` | requirement `rkind_not_type` → `rkind_not_sort` |
| `ret_pi_dom_w_ok` (also) | writes `PI_BODY` smalls `s1 = 0` for a Prop domain, `s1 = level + 1` for a Type domain (§1.3) |
| `ret_cmp_w_r` `APP_APP` branch | pushes `CMP_APP_TY` instead of `CMP_APP_L` (§1.6 site 1) |
| `ret_cmp_app_l` | sets `cmp_ty` from the popped `CMP_APP_L` frame's `r3` before the args comparison |
| `ret_cmp_eta_w` | carries the codomain ref in `CMP_ETA_D`'s `r4` |
| `ret_cmp_eta_d` | walk gains the second `COPY` item (codomain → `body_ty` register); `CMP_ETA_B` carries it in `r2` |
| `ret_cmp_eta_b` | sets `cmp_ty` from the popped `CMP_ETA_B` frame's `r2` |
| `ret_cmp_rec_m` | starts the `CMP_REC_B_BUILD` walk instead of pushing `CMP_REC_B` |
| `ret_cmp_rec_b` | starts the `CMP_REC_S_BUILD` walk instead of pushing `CMP_REC_S` |
| `_try_catch_error` | two new catch rules (§1.7) |

No `CMP_W_R` dispatch action changes: `cmp_ty` is consumed at `COMPARE`
entry (§1.4), so by the time any `CMP_W_R` action fires, `ty` is already
none. `CMP_W_R` gains one new pair case, `PROP_PROP` → `True` (two
propositions are equal iff both are `Prop` — structural, no threading).

### 2.2 New derived bits

Five new derived bits; `FEATURE_DIM` 156 → **165** (+4 from the kind
groups growing 12 → 13, +5 below):

| Bit | Definition |
|---|---|
| `rkind_is_prop` | res kind == `PROP` (1 bit copy) |
| `rkind_is_sort` | `rkind_is_type` OR `rkind_is_prop` (1 unit) |
| `rkind_not_sort` | neither (1 unit) |
| `ty_set` | `ty_sel != none` (1 threshold unit, fan-in 18) |
| `ty_not_set` | `ty_sel == none` (1 unit) |

The level-max entry in the derived-bit registry grows 16 → 20 pairs: the
domain level now ranges over −1..3 (5 values, `s1` shifted) against codomain
levels 0..3 (4 values). `w_gt`, `wkind_is_lampi`, `wkind_is_leaf`
(`PROP` joins the leaf set, §1.1), and the comparison-bits entry are
otherwise unchanged — except `wkind_is_leaf` now includes `PROP`, which
is a definition change, not a count change.

### 2.3 Dimensions and W_CTRL growth

| Quantity | Before | After |
|---|---|---|
| `N_KINDS` | 12 | **13** |
| `SLOT_DIM` (N_KINDS + 4 levels + 8 var-idx) | 24 | **25** |
| `N_FRAME_KINDS` | 53 | **59** (+6: `CMP_TY`, `CMP_TY_W`, `CMP_APP_TY`, `CMP_APP_TY_W`, `CMP_REC_B_BUILD`, `CMP_REC_S_BUILD`) |
| `FRAME_DIM` | 10,417 | **10,423** |
| `FEATURE_DIM` | 156 | **165** |
| `N_ACTIONS` | 116 | **127** |
| `W_CTRL` | 156 × 116 | **165 × 127** |

`MAX_CTRL` (14), `MAX_CTX` (8), `MAX_WSTACK` (7), `N_SLOTS` (2047),
`POOL_SIZE` (16), `N_SRC` (18) are **unchanged by this design** — but see
open question OQ1: if the re-measurement (§3.4) finds ctrl depth past 14
(the type-check frames nest two deeper than a bare comparison), `MAX_CTRL`
grows and the shift / liveness / fail-path entries grow with it, and the
count estimate in §2.4 must be recomputed from the measured bounds, not
from this table.

The `s1` level shift (§1.3) lives in two action bodies only
(`_act_ret_pi_dom_w_ok` writes, `_act_ret_pi_body_w_ok_type` reads). The
`REC` frames' use of `s1`/`s2` as a motive ref `(sel, ptr)` is untouched —
the convention is per frame kind, and `PI_BODY`'s `s1` was already a level,
never a sel.

### 2.4 Count estimate (pre-build)

Registry discipline as before: nonzero params, analytic entries disclosed,
never tightened. Baseline 1,338,752 (26 entries). Deltas, each recomputed
from the dimensions in §2.3:

| Entry | Before | After | Δ |
|---|---|---|---|
| Register-file per-register gating (16 × 2047 × SLOT_DIM) | 786,048 | 819,200 | +33,152 |
| Node-read slot extraction (2047 × SLOT_DIM) | 49,128 | 51,175 | +2,047 |
| Node-read sel mux (18 × SLOT_DIM) | 432 | 450 | +18 |
| Node-write (2 × 2047 × SLOT_DIM) | 98,256 | 102,350 | +4,094 |
| Ctrl shift-down (13 × FRAME_DIM) | 135,421 | 135,499 | +78 |
| Ctrl shift-up (13 × FRAME_DIM) | 135,421 | 135,499 | +78 |
| Frame write routing (FRAME_DIM) | 10,417 | 10,423 | +6 |
| Liveness OR (16 × (N_SEL_FIELDS + 1); N_SEL_FIELDS 103 → 104, +`ty_sel`) | 1,664 | 1,680 | +16 |
| Fail-path (N_FRAME_KINDS × 14 + 98 + 504) | 1,344 | 1,428 | +84 |
| Eta error-catch construction | 2,334 | 2,336 | +2 |
| Catch resumptions (`CMP_TY`, `CMP_APP_TY`) — **estimate** | 0 | ~2,500 | ~+2,500 |
| Derived-bit threshold layers | 337 | ~346 | +9 |
| W_CTRL + bias (reqs +29, bias +11) | 430 | ~470 | +40 |
| Comparison bits | 512 | 512 | 0 |
| All other entries (ctx/walk shifts and routing, ptr permutations, free-stack) | — | — | 0 |

**Estimated total: 1,338,752 + 42,124 ≈ 1,380,876 ≈ 1.381M (+3.1%).**

Error bars, stated honestly: the catch-resumption entry (~2,500) is the
softest number in the table (±1,000 — the shared scan plus two resumptions
has not been built, and its construction shape is estimated by analogy with
the eta entry); the whole total inherits the prior ±500 softness (the 512
comparison-bits literal and the `~130` `w_gt` component, disclosed in §0).
**The build measures the count; this table is the prediction the build is
checked against, not the count itself.** If OQ1 resolves to a `MAX_CTRL`
growth, the shift / liveness / fail-path / eta rows are recomputed from the
measured `MAX_CTRL` and the total moves with them.

## 3. Verification plan

### 3.1 Lockstep bar: 41 → 71 cases

Same pattern as rungs 1–2: the RefMachine and the MatrixMachine run the
same cases; every step's canonical snapshot must match; verdicts and
failure paths must match kernel_dt. The bar extends by the Prop suite
(`test_kernel_dt_prop.py`, 29 checks: 15 ok, 3 reject, 5 defeq, 1 defeq_ty,
5 infer-reject):

| New cases | Count | Source |
|---|---|---|
| Check (accept) | 15 | suite `expect_ok` (False/True/And encodings, impredicative Pi checks, Rec into Prop, verdict-level irrelevance) |
| Check (reject) | 3 | suite `expect_reject` (Prop-motive Rec rejections, rung-2 regressions still rejecting) |
| Infer (reject) | 5 | suite `expect_infer_reject` |
| Infer (accept) | 2 | **new**: impredicative Pi → `PROP` node; `Prop` → `TYPE(0)` node. Requires the infer-case shape to gain an accept form (expected result type); the existing 6 infer cases are all rejections. |
| Defeq | 5 | suite `expect_defeq` (untyped irrelevance pair → False; App threading `f p ≡ f q` → True; App control `f p ≢ g q` → False; `False ≡ False` → True; `False ≢ True` → False) |

**Bar target: 71/71 verdict + failure-path.** The suite's 1 `expect_defeq_ty`
call (the irrelevance pair with `ty` threaded directly) has **no machine
entry point and is deliberately not added**: the machine's defeq entry
mirrors kernel_dt's top-level call, which passes `ty=None` (neither `check`
nor `infer` ever threads a type into a top-level defeq). The direct form is
covered by the plain-kernel suite and by the seal; the machine exercises
the same short-circuit through the App, eta, and check paths (§4). If Zack
wants the direct form in the bar, the escape hatch is an optional `ty`
input on the defeq entry — a decision for him, not a gap the build fills
silently.

### 3.2 Count method

Same as rungs 1–2: count nonzero params of the built matrices plus the
analytic registry entries, with the disclosure rule carried forward —
analytic entries are disclosed as analytic, never tightened to make the
number prettier. The build reports the measured count against the §2.4
prediction entry by entry; any entry that misses its prediction by more
than its stated error bar is a finding, not a rounding error. The two known
soft entries (comparison bits 512, `w_gt ~130`) carry forward unchanged.

### 3.3 Independent check

Same plan as rungs 1–2, with one process fix: **the harness lives in the
package, not in `/tmp`** — the rung-2 independent-check harness script was
lost to `/tmp` cleanup, and its numbers survive only in
`MATRIX_MACHINE_STATUS.md`. The Prop harness is a package file from the
start.

The check re-derives, from the state layouts alone: the `W_CTRL` rows for
the 11 new actions and the split (hand-derived req lists, compared against
the built matrix); the `s1` level shift (the independent checker reads the
`PI_BODY` frame's `s1` and applies `max(s1 − 1, j)` itself); the new
one-hot fields, validated strictly — `ty_sel` 19-dim sums to exactly 1,
every slot kind one-hot is 13-dim and sums to exactly 1 (this is the check
that would have caught bug 2's truncation); the count reproduction against
the §2.4 table; and the sealed-file hashes (new hashes recorded for the
extended `kernel_dt.py` v0.3 — unchanged by this build — and for the new
machine files).

### 3.4 Bounds re-measurement

Same tools as rungs 1–2 (`measure_bounds.py`, the RefMachine harness,
`measure_live_regs2.py`), re-run over the 71-case bar. Expected
directions, to be confirmed by measurement, not assumed:

- **Term depth:** likely unchanged (current max 10, `App(App(add,2),3)`).
  The deepest new terms are the step Pi and `App(motive, Zero)` (depth
  ~4–5), and the Prop encodings are shallow Pi chains.
- **Ctrl depth:** may grow past 14 (current max). A threaded App
  comparison now nests `CMP_APP_TY` + `CMP_APP_TY_W` over the funcs
  comparison, and a `CMP_TY` over that. If it passes 14, `MAX_CTRL` grows
  (OQ1) and §2.4 is recomputed.
- **Steps:** grows (current max 1050). Every threaded comparison now pays
  an infer + whnf of the type; the bar gains 30 cases.
- **Live regs:** may grow past 15 (current max). The `ty` register and the
  carried domain / Pi / body-type refs are new live roots.
- **Fuel:** the whnf fuel bound is unchanged in kind; the step bound must
  be re-measured against the longest Prop case.

### 3.5 Still floor plan

Same 4-phase method as `still_checker_dt.py` (baseline lockstep, coverage,
whole-entry prunes, batch + twins), re-run unchanged against the new
registry. Both layers reported together, as always — the layer boundary is
unchanged: the `ty` register is action-written state, not `__init__`
state, so it does not move the boundary (the boundary is the `__init__`
ctx writes, direct assignment bypassing the write path). The new registry
entries (gating +33,152; catch constructions) are measured the same way.
Expected: the floor share shifts slightly (gating is a larger share of the
baseline); the floor is against the **71-case** bar, not the 41-case bar,
and is not a universal minimum — same caveat as before. The two new catch
resumptions are expected to measure never-fired (§1.7); the `CMP_TY_W`
notprop path is expected to measure heavily fired (every threaded
comparison at a non-Prop type passes through it — all 41 existing cases
exercise it once threading is live).

## 4. Falsification conditions

Stated in advance; the build is checked against them. Each names the
expected weights-kernel behavior, not just the plain-kernel verdict.

**F1 — the irrelevance pair.** `A : Prop`; `p = λ x y. x`, `q = λ x y. y`,
both of type `A → A → A`. The two proofs have different normal forms and
are **not** convertible untyped.

- Direct (plain kernel, `defeq` with `ty = A → A → A`): **True**. The
  machine has no entry for this form (§3.1); it is exercised through:
- App threading: `f : Π x:(A → A → A). Type 0`, `f p ≡ f q` → **True**
  (the funcs comparison threads the Pi type, the args comparison threads
  its domain `A → A → A`, the irrelevance check fires on the args because
  `A → A → A : Prop`... precisely: inferring the threaded domain gives a
  type whose whnf is `Prop` — wait, the domain `A → A → A` is itself a
  proposition only if its own type is `Prop`. `A → A → A` is a Pi into
  `A`, and `A : Prop`, so the Pi is a Prop by the impredicative rule; the
  entry check infers it and whnf's to `Prop` → fires). Control:
  `f p ≢ g q` → **False** (different funcs, no short-circuit can save it).
- Untyped: `defeq` entry on `(p, q)` with no type → **False**.
- Verdict level: checking a term of type `f q` against expected type
  `f p` → **accept** (the check's defeq threads the type through the App
  case and the irrelevance fires).

If the machine returns `False` for the App-threading case, the threading
is broken; if it returns `True` for the untyped pair, the short-circuit
fires where no type was threaded (the worst failure mode — a spurious
`True`).

**F2 — the impredicative Pi.** `Π A:Type 0. (A → False) → False`, where
`False = Π P:Prop. P`.

- `infer` → a **`PROP` node** (not `TYPE(1)`). The codomain
  `(A → False) → False` is a Pi into `False`, and `False : Prop`, so the
  outer Pi is a Prop — the domain `Type 0` does not lift it.
- `check` against `Prop` → **accept**. `check` against `Type 1` →
  **reject** (it is a Prop, not a `Type 1`).
- Predicative control: `Π A:Type 0. A → A` → `infer` gives **`TYPE(1)`**
  (domain level 0, codomain level 0... precisely: domain `Type 0`, codomain
  `A : Type 0`, max = 0 — the Pi itself is `Type 1` because a Pi's level
  is one above the max of its domain and codomain levels... in kernel_dt
  the Pi rule gives `Type (max(i, j) + 1)`? No — see the correction below.)

Correction, stated plainly rather than smoothed over: the exact level
arithmetic for the predicative case is whatever `kernel_dt.py`'s Pi rule
says (`RULES_DT.md` §3, v0.3). The design's falsifiable claim is the
**discriminator**, not the arithmetic: the impredicative Pi infers to
`PROP` and the predicative control infers to a `TYPE` node whose level
matches the plain kernel's. The bar's check case
("`Π A:Type 0. A → A : Type 1`", already in the 41) pins the predicative
level; the new infer case pins the impredicative one to `PROP`. If the
machine gives `TYPE` for the impredicative Pi, the impredicative branch
is broken; if it gives `PROP` for the predicative control, the branch
condition is inverted.

**F3 — the non-firing edge.** `False ≢ True` → **False**, and
`False ≡ False` → **True**, both structurally. If the machine returns
`True` for `False ≢ True`, the short-circuit is firing on the sort `Prop`
itself (inferring `Prop` gives `Type 0`, not `Prop` — the fire condition
must not trigger). This is the case that guards the exact fire condition
in §1.4.

**F4 — Rec into Prop.** A `Rec` with a Prop motive, checked against a
proposition, must **accept**; the base comparison threads `P Zero` and the
step comparison threads the step Pi, and irrelevance fires inside them
where the threaded type is a proposition. The rung-2 regressions still
reject: a `Nat → Nat` motive and a neutral codomain (already in the bar).

## 5. Risks

### 5.1 Bug 1's analog: reading `res` where a frame-carried ref belongs

Bug 1 was `CMP_W_R` reading the pre-whnf right from the frame's `r2`
instead of the whnf'd right in `res`. The analog in this design is the
`CMP_TY_W` notprop resumption: at that point `res` holds the whnf'd
**sort** (the type's type), and the comparison must resume on the
**pre-whnf** `(l, r)` carried in the `CMP_TY` frame. Reading `res` as `l`
or `r` there would compare the sort against a term — a silent wrong
verdict, not a crash. Mitigations, in order: (a) the design places the
type check at entry (§1.5), so no whnf result exists yet to confuse with a
term; (b) the `CMP_TY` frame's refs are written once at `cmp_start_ty`
and never updated — the notprop handler reads them verbatim; (c) the
notprop path is exercised by all 41 existing cases the moment threading
goes live (every App / eta / Rec comparison now pays the type check and
takes the notprop branch at a non-Prop type), so a res-vs-frame slip
diverges on the first lockstep run, exactly as bug 1 did at step 15 of an
eta case. The same discipline applies to the `CMP_APP_TY_W` Pi branch:
`dom_ref` is the left child of the whnf'd Pi **in `res` at that moment**
(read before any further step clobbers it), and `cmp_ty` is the Pi ref
itself — both read at the handler, never deferred.

### 5.2 Bug 2's analog: a stale constant sizing a new one-hot

Bug 2 was `N_SRC = 10` where the encoding needs 18; a truncated one-hot
decoded to all-zero and the canonical snapshot comparison caught it. Three
analogs in this design:

- (a) The new `ty_sel` field must be **19-dim** (`RES_SEL_DIM`), sized
  from `N_SRC`, never from `W.N_SRC` (10, the dead `SOURCES` list in
  `weights_kernel_dt.py` — that list is a trap; the design says so
  explicitly so the build does not copy a dim from it).
- (b) The kind one-hot grows 12 → 13. Every hardcoded `12` (kind slices
  `KIND_OFF:KIND_OFF + 12`, feature-group widths) must become `N_KINDS`.
  The build step includes a grep for hardcoded `12` / `24` in the action
  bodies and the feature construction.
- (c) The `s1` level shift adds index 4 to a field that held 0..3. Any
  hardcoded range check on `s1` (0..3) must become 0..4.
- Mitigation for all three: the independent check's strict one-hot
  validation (§3.3) — every one-hot must sum to exactly 1 — catches
  truncation the way the lockstep's canonical comparison caught bug 2.
  A truncated `ty_sel` decodes to `none` (index 18 is the none slot; a
  10-wide field truncated from a 19-wide one-hot reads all-zero, which
  argmaxes to 0 — a wrong register, not none — and the snapshot diverges).

### 5.3 The s1 level shift (new risk)

The shift (`s1 = level + 1`, `max(fr[5] − 1, j)`) is confined to two
actions (§1.3), but an off-by-one in either silently shifts every
predicative Pi level by one. Falsifier: the bar's Pi-level cases — the
existing "`Π A:Type 0. A → A : Type 1`" check case and the new
impredicative infer case (§4, F2). If the shift is wrong, the predicative
case rejects (level mismatch) on the first lockstep run.

### 5.4 The eta body-type COPY (new risk, sharpest claim)

§1.6 site 2 claims `body_ty` is a plain `COPY` of the codomain — no
substitution walk — because the binder's removal and the `z`-push cancel.
If the derivation is wrong, the irrelevance short-circuit fires on the
wrong type (or fails to fire) inside every eta-expanded body comparison
at a Prop codomain. Falsifier: the verdict-level check case (F1) and any
eta-at-Prop case in the bar. The derivation is written out in §1.6 so the
build can re-derive it from the de Bruijn conventions rather than trusting
the sentence; if the re-derivation disagrees, the derivation is wrong, not
the lockstep.

### 5.5 The App func-type infer (new risk)

`CMP_APP_TY` runs `infer` on the left func **inside** `COMPARE`, in the
comparison's current ctx. If the ctx is wrong (stale, or the func's free
variables resolve against the wrong depth), the func type is wrong and
the threading misfires — silently, as a wrong `True`/`False` rather than
an error. Falsifier: the App threading pair (`f p ≡ f q` must be `True`)
and the App control (`f p ≢ g q` must be `False`). Both are in the bar
(§3.1).

### 5.6 Catch priority (new risk, bar-unreachable)

The three catches (§1.7) are ordered topmost-first. If the scan picks the
wrong one, an infer failure inside an eta body comparison returns `False`
(the eta resumption) instead of resuming untyped (the `CMP_TY`
resumption), or vice versa. No bar case exercises this — every threaded
type in the bar is well-typed — so the bar cannot falsify it. It is
verified by code review and by the independent check's hand-derived
actions (§3.3), and the Still measures all three catches' firing counts
(the two new ones expected never-fired). If a future case ever fires one,
the firing count is the signal that the priority was tested.

## 6. Open questions

- **OQ1 — ctrl depth.** Does the 71-case bar's ctrl depth stay ≤ 14, or
  do the `CMP_TY` / `CMP_APP_TY` nestings push it past 14? Decides whether
  `MAX_CTRL` grows and §2.4 is recomputed. Measured by the build (§3.4),
  not decided here.
- **OQ2 — catch-resumption cost.** Does the shared-scan + two-resumption
  construction cost ~2,500 as estimated, or materially more? Measured by
  the build (§2.4). The estimate's error bar is ±1,000.
- **OQ3 — the direct defeq-with-ty entry.** Deliberately not added (§3.1).
  If Zack wants the irrelevance pair's direct form in the machine bar, the
  defeq entry gains an optional `ty` input. His call, not the build's.
- **OQ4 — Prop suite conversion.** Do all 15 ok / 3 reject / 5 defeq /
  5 infer-reject Prop cases convert via `convert_case` + the new
  `("prop",)` leaf without further encoding work (contexts binding
  Prop-typed variables, `Rec` with Prop motives)? Expected yes; the build
  confirms case by case, and any case that does not convert is a finding,
  not a skip.

## 7. Suggested build order

1. RefMachine: `PROP` leaf + `("prop",)` encoding; sort checks; `cmp_ty`
   + `CMP_TY` flow; the four threading sites; the two new catches. Lockstep
   harness first against the RefMachine alone (verdicts vs kernel_dt on
   the 71 cases) before touching the MatrixMachine.
2. MatrixMachine: dimensions (`N_KINDS`, `SLOT_DIM`, frame kinds); the 11
   new actions + the split; the modified actions; `ty_sel`/`ty_ptr` state,
   snapshot, liveness; `W_CTRL` rebuild.
3. Lockstep 71/71 (verdict + failure-path + canonical snapshot).
4. Count against the §2.4 prediction, entry by entry.
5. Independent check (package file, §3.3) + sealed-file hashes.
6. Still floor, both layers, against the 71-case bar.
7. Fold offer to Zack (plain kernel + weights kernel + floor, complete
   rung) — the fold itself is his call, as before.

## 8. What this design does not cover

- The REPL front end does not parse `Prop` yet (kernel/suite only this
  rung) — no REPL change is needed for the weights kernel, whose entries
  take de Bruijn terms.
- No change to the repo, the zip, or any package file — this document is
  the only artifact.
- No claim about the Prop weights kernel's Still floor numbers — those are
  measured in step 6 of §7, not predicted here.
- No self-improving harness. The improvement mechanism is the interaction
  itself: this design is slightly better than the rungs 1–2 design because
  it carries the two lockstep-caught bugs forward as named risks (§5)
  instead of rediscovering them.
