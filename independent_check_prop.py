"""Independent check for the Prop weights kernel (design §3.3).

Written from the state layouts alone. Does NOT reuse run_lockstep()
or MatrixMachine.decode(). Package file (never /tmp) — the rung-2
harness was lost to /tmp cleanup.

Checks:
  A. Fresh lockstep: my own snapshot/decode for both machines,
     compared step for step on all 72 cases, with strict one-hot
     validation (every field must sum to exactly 1 — no silent
     argmax of an all-zero vector, the sel>=10 failure mode).
  B. Hand-derived W_CTRL rows for the new/split/modified actions,
     compared against the built matrix.
  C. The s1 level shift, read from a live PI_BODY frame.
  D. Count reproduction from the dimensions.
  E. Sealed-file hashes (kernel_dt.py v0.3 unchanged by this build).
  F. RefMachine verdicts vs kernel_dt directly on all 72 cases.
"""
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import kernel_dt as kdt
import matrix_machine_dt as M
import weights_kernel_dt as W

# ---------------------------------------------------------------------------
# Layout, re-derived from the dimensions (not imported offsets)
# ---------------------------------------------------------------------------

N_SLOTS = M.N_SLOTS            # 2047
N_KINDS = M.N_KINDS            # 13
SLOT_DIM = M.SLOT_DIM          # 25
N_SRC = M.N_SRC                # 20
RES_SEL_DIM = M.RES_SEL_DIM    # 21
DEST_DIM = M.DEST_DIM          # 19
N_FRAME_KINDS = M.N_FRAME_KINDS  # 59
FRAME_DIM = M.FRAME_DIM        # 10437
REF_DIM = (N_SRC + 1) + N_SLOTS  # 2068
CTX_SLOT_DIM = 1 + N_SRC + N_SLOTS  # 2068
WALK_DIM = (1 + 2 + N_SRC + N_SLOTS + N_SRC + N_SLOTS + 11 + 11
            + RES_SEL_DIM + N_SLOTS)  # 6227
MAX_CTRL = M.MAX_CTRL
MAX_CTX = M.MAX_CTX
MAX_WSTACK = M.MAX_WSTACK
POOL_SIZE = M.POOL_SIZE
KINDS = M.KINDS
FRAME_KINDS = M.FRAME_KINDS
MODES = W.MODES
FAIL_KINDS = W.FAIL_KINDS
PATH_SEGS = W.PATH_SEGS
N_PATH_SEGS = W.N_PATH_SEGS
MAX_PATH_LEN = W.MAX_PATH_LEN

# Frame field offsets (re-derived).
FR_PRESENT = 0
FR_KIND = 1
FR_R1 = FR_KIND + N_FRAME_KINDS
FR_R2 = FR_R1 + REF_DIM
FR_R3 = FR_R2 + REF_DIM
FR_R4 = FR_R3 + REF_DIM
FR_S1 = FR_R4 + REF_DIM
FR_S2 = FR_S1 + N_SRC
FR_SAVED_DEST = FR_S2 + N_SLOTS
FR_WDST = FR_SAVED_DEST + DEST_DIM
assert FR_WDST + DEST_DIM == FRAME_DIM
# Walk item offsets (re-derived).
WK_PRESENT = 0
WK_TASK = 1
WK_SSEL = WK_TASK + 2
WK_SPTR = WK_SSEL + N_SRC
WK_DSEL = WK_SPTR + N_SLOTS
WK_DPTR = WK_DSEL + N_SRC
WK_P1 = WK_DPTR + N_SLOTS
WK_P2 = WK_P1 + 11
WK_RSEL = WK_P2 + 11
WK_RPTR = WK_RSEL + RES_SEL_DIM
assert WK_RPTR + N_SLOTS == WALK_DIM


def _onehot_idx(vec, what):
    """Index of the 1 in a one-hot vector; STRICT: the vector must
    sum to exactly 1 and have exactly one entry equal to 1."""
    s = float(vec.sum())
    if abs(s - 1.0) > 1e-9:
        raise AssertionError("%s: one-hot sums to %r, not 1" % (what, s))
    i = int(np.argmax(vec))
    if abs(float(vec[i]) - 1.0) > 1e-9:
        raise AssertionError("%s: argmax entry is %r, not 1" % (what, vec[i]))
    return i


def _sel_idx(vec, what):
    return _onehot_idx(vec, what)


# ---------------------------------------------------------------------------
# A. Fresh snapshots
# ---------------------------------------------------------------------------

def my_ref_snapshot(m):
    """Canonical snapshot of a RefMachine, written from its state."""
    def ref_tup(ref):
        return None if ref is None else (int(ref[0]), int(ref[1]))
    ctrl = []
    for fr in m.ctrl:
        ctrl.append((fr[0], ref_tup(fr[1]), ref_tup(fr[2]),
                     ref_tup(fr[3]), ref_tup(fr[4]), int(fr[5]),
                     int(fr[6]), int(fr[7]), int(fr[8])))
    wstack = []
    for it in m.wstack:
        wstack.append((it[0], int(it[1]), int(it[2]), int(it[3]),
                       int(it[4]), int(it[5]), int(it[6]), int(it[7]),
                       int(it[8])))
    regs = [tuple(r) for r in m.regs]
    return {
        "mode": m.mode,
        "fsel": int(m.fsel), "fptr": int(m.fptr),
        "asel": int(m.asel), "aptr": int(m.aptr),
        "res_sel": int(m.res_sel), "res_ptr": int(m.res_ptr),
        "res_bool": m.res_bool, "res_level": m.res_level,
        "dest": int(m.dest),
        "cmp_ty": (None if m.cmp_ty is None
                   else (int(m.cmp_ty[0]), int(m.cmp_ty[1]))),
        "ctx": tuple((int(s), int(p)) for s, p in m.ctx),
        "ctrl": tuple(ctrl),
        "wstack": tuple(wstack),
        "regs": tuple(regs),
        "fail_path": tuple(m.fail_path), "fail_kind": m.fail_kind,
        "free": tuple(m._free), "step_allocs": tuple(sorted(m._step_allocs)),
        "steps": int(m.steps),
    }


def _decode_ref(off, vec, what):
    """A (sel, ptr) ref from a frame field: sel one-hot (RES_SEL_DIM)
    then ptr one-hot (N_SLOTS). None when sel == N_SRC — in which
    case the ptr field is all zeros by construction (not a one-hot)
    and is not validated."""
    s = _onehot_idx(vec[off:off + RES_SEL_DIM], what + " sel")
    if s == N_SRC:
        return None
    p = _onehot_idx(vec[off + RES_SEL_DIM:off + RES_SEL_DIM + N_SLOTS],
                    what + " ptr")
    return (s, p)


def _decode_frame(slot_vec):
    """One ctrl-slot vector -> the RefMachine frame tuple."""
    if slot_vec[FR_PRESENT] < 0.5:
        return None
    kind = FRAME_KINDS[_onehot_idx(
        slot_vec[FR_KIND:FR_KIND + N_FRAME_KINDS], "frame kind")]
    refs = [_decode_ref(off, slot_vec, "frame ref %d" % j)
            for j, off in enumerate((FR_R1, FR_R2, FR_R3, FR_R4))]
    s1 = _onehot_idx(slot_vec[FR_S1:FR_S1 + N_SRC], "frame s1")
    s2 = _onehot_idx(slot_vec[FR_S2:FR_S2 + N_SLOTS], "frame s2")
    sd = _onehot_idx(slot_vec[FR_SAVED_DEST:FR_SAVED_DEST + DEST_DIM],
                     "frame saved_dest")
    wd = _onehot_idx(slot_vec[FR_WDST:FR_WDST + DEST_DIM], "frame wdst")
    return (kind, refs[0], refs[1], refs[2], refs[3], s1, s2,
            -1 if sd == POOL_SIZE else sd,
            -1 if wd == POOL_SIZE else wd)


def _decode_walk(slot_vec):
    if slot_vec[WK_PRESENT] < 0.5:
        return None
    task = "COPY" if _onehot_idx(slot_vec[WK_TASK:WK_TASK + 2],
                                 "walk task") == 0 else "SUBST"
    ssel = _onehot_idx(slot_vec[WK_SSEL:WK_SSEL + N_SRC], "walk ssel")
    sptr = _onehot_idx(slot_vec[WK_SPTR:WK_SPTR + N_SLOTS], "walk sptr")
    dsel = _onehot_idx(slot_vec[WK_DSEL:WK_DSEL + N_SRC], "walk dsel")
    dptr = _onehot_idx(slot_vec[WK_DPTR:WK_DPTR + N_SLOTS], "walk dptr")
    p1 = _onehot_idx(slot_vec[WK_P1:WK_P1 + 11], "walk p1")
    p2 = _onehot_idx(slot_vec[WK_P2:WK_P2 + 11], "walk p2")
    rsel = _onehot_idx(slot_vec[WK_RSEL:WK_RSEL + RES_SEL_DIM], "walk rsel")
    rptr = _onehot_idx(slot_vec[WK_RPTR:WK_RPTR + N_SLOTS], "walk rptr")
    return (task, ssel, sptr, dsel, dptr, p1, p2,
            -1 if rsel == N_SRC else rsel, rptr)


def my_mat_snapshot(mat):
    """Canonical snapshot of a MatrixMachine, from its raw arrays.
    Strict one-hot validation throughout."""
    # Scalar fields.
    mode = MODES[_onehot_idx(mat.mode, "mode")]
    fsel = _sel_idx(mat.fsel, "fsel")
    fptr = _onehot_idx(mat.fptr, "fptr")
    asel = _sel_idx(mat.asel, "asel")
    aptr = _onehot_idx(mat.aptr, "aptr")
    res_sel_i = _onehot_idx(mat.res_sel, "res_sel")
    res_sel = -1 if res_sel_i == N_SRC else res_sel_i
    res_ptr = _onehot_idx(mat.res_ptr, "res_ptr")
    rb = _onehot_idx(mat.res_bool, "res_bool")
    rl = _onehot_idx(mat.res_level, "res_level")
    dest_i = _onehot_idx(mat.dest, "dest")
    dest = -1 if dest_i == POOL_SIZE else dest_i
    ty_sel_i = _onehot_idx(mat.ty_sel, "ty_sel")
    ty_ptr = _onehot_idx(mat.ty_ptr, "ty_ptr")
    cmp_ty = None if ty_sel_i == N_SRC else (ty_sel_i, ty_ptr)
    # Ctrl stack (slot 0 = top; RefMachine index 0 = bottom).
    d = 0
    for i in range(MAX_CTRL):
        if mat.ctrl[i * FRAME_DIM + FR_PRESENT] > 0.5:
            d += 1
    ctrl = []
    for j in range(d):
        fr = _decode_frame(mat.ctrl[(d - 1 - j) * FRAME_DIM:
                                    (d - j) * FRAME_DIM])
        if fr[0] in ("PI_BODY", "PI_BODY_W"):
            # s1 stored shifted (+1): un-shift for the canonical form.
            fr = (fr[0], fr[1], fr[2], fr[3], fr[4], fr[5] - 1,
                  fr[6], fr[7], fr[8])
        ctrl.append(fr)
    # Ctx stack (slot 0 = innermost).
    ctx = []
    for i in range(MAX_CTX):
        base = i * CTX_SLOT_DIM
        if mat.ctx[base] < 0.5:
            break
        s = _onehot_idx(mat.ctx[base + 1:base + 1 + N_SRC], "ctx sel")
        p = _onehot_idx(mat.ctx[base + 1 + N_SRC:
                                base + 1 + N_SRC + N_SLOTS], "ctx ptr")
        ctx.append((s, p))
    # Walk stack (slot 0 = top).
    wd = 0
    for i in range(MAX_WSTACK):
        if mat.wstack[i * WALK_DIM + WK_PRESENT] > 0.5:
            wd += 1
    wstack = []
    for j in range(wd):
        wstack.append(_decode_walk(
            mat.wstack[(wd - 1 - j) * WALK_DIM:(wd - j) * WALK_DIM]))
    # Register file: vectorized decode + strict one-hot validation.
    # The kind one-hot must sum to exactly 1. Level/idx one-hots sum
    # to 0 or 1 on their own terms: the walk actions write kind-only
    # nodes for LAM/PI/APP/SUCC/REC and kind+idx for VAR (the level
    # is absent, i.e. 0 by the decode's argmax convention — the
    # RefMachine's write_node defaults level/idx to 0 the same way).
    # A sum other than 0 or 1 is a corruption.
    regs = []
    for r in range(mat.pool_size):
        tree = mat.regs[r]
        kinds = np.argmax(tree[:, W.KIND_OFF:W.KIND_OFF + N_KINDS], axis=1)
        levels = np.argmax(tree[:, W.LEVEL_OFF:W.LEVEL_OFF + W.LEVELS], axis=1)
        idxs = np.argmax(tree[:, W.IDX_OFF:W.IDX_OFF + W.VAR_IDX], axis=1)
        present = tree.sum(axis=1) >= 0.5
        if np.any(present):
            ksum = tree[present][:, W.KIND_OFF:W.KIND_OFF + N_KINDS].sum(axis=1)
            lsum = tree[present][:, W.LEVEL_OFF:W.LEVEL_OFF + W.LEVELS].sum(axis=1)
            isum = tree[present][:, W.IDX_OFF:W.IDX_OFF + W.VAR_IDX].sum(axis=1)
            if not np.all(np.abs(ksum - 1.0) < 1e-9):
                raise AssertionError(
                    "reg %d: a non-empty slot's kind one-hot does not sum to 1" % r)
            if not (np.all((np.abs(lsum) < 1e-9) | (np.abs(lsum - 1.0) < 1e-9))
                    and np.all((np.abs(isum) < 1e-9) | (np.abs(isum - 1.0) < 1e-9))):
                raise AssertionError(
                    "reg %d: a non-empty slot's level/idx one-hot is not 0 or 1" % r)
        nodes = tuple(
            W.EMPTY_NODE if not present[p] else
            (KINDS[int(kinds[p])], int(levels[p]), int(idxs[p]))
            for p in range(N_SLOTS))
        regs.append(nodes)
    # Free stack + fail state.
    free = []
    for i in range(mat.free_depth):
        free.append(int(np.argmax(mat.free_stack[i])))
    fail_path = []
    for j in range(MAX_PATH_LEN):
        s = PATH_SEGS[_onehot_idx(mat.fail_path[j], "fail_path seg")]
        if s != "":
            fail_path.append(s)
    fail_kind = FAIL_KINDS[_onehot_idx(mat.fail_kind, "fail_kind")]
    return {
        "mode": mode,
        "fsel": fsel, "fptr": fptr, "asel": asel, "aptr": aptr,
        "res_sel": res_sel, "res_ptr": res_ptr,
        "res_bool": None if rb == 0 else (rb == 1),
        "res_level": None if rl == 0 else rl - 1,
        "dest": dest, "cmp_ty": cmp_ty,
        "ctx": tuple(ctx), "ctrl": tuple(ctrl), "wstack": tuple(wstack),
        "regs": tuple(regs),
        "fail_path": tuple(fail_path), "fail_kind": fail_kind,
        "free": tuple(free),
        "step_allocs": tuple(sorted(
            int(i) for i in np.where(mat.step_allocs > 0.5)[0])),
        "steps": int(mat.steps),
    }


def my_lockstep_run(ref, mat, label):
    """Step both machines; compare my snapshots every step."""
    n_steps = 0
    while True:
        rs = my_ref_snapshot(ref)
        ms = my_mat_snapshot(mat)
        if rs != ms:
            keys = sorted(set(rs) | set(ms))
            for k in keys:
                if rs.get(k) != ms.get(k):
                    return False, ("DIVERGE %s at step %d: %s ref=%r mat=%r"
                                   % (label, ref.steps, k,
                                      rs.get(k), ms.get(k)))
            return False, "DIVERGE %s at step %d (no key differs?)" % (
                label, ref.steps)
        if ref.mode in ("HALT", "ERROR") or mat._mode_name() in ("HALT", "ERROR"):
            if ref.mode != mat._mode_name():
                return False, ("mode mismatch %s: ref %s mat %s"
                               % (label, ref.mode, mat._mode_name()))
            break
        ref.step()
        mat.step()
        n_steps += 1
        if n_steps > 200000:
            return False, "step budget exceeded"
    return True, ""


# ---------------------------------------------------------------------------
# B. Hand-derived W_CTRL rows (design §2.1)
# ---------------------------------------------------------------------------

# (action name, hand-derived req list). Derived from the design table,
# not copied from ACTION_SPECS.
_M = W.MODE
_K = W.KIND
_FK = W.FRAME_KIND
HAND_ROWS = [
    # 12 new actions.
    ("inf_prop", [("mode", _M["INFER"]), ("fkind", _K["PROP"])]),
    ("ret_pi_body_w_ok_prop",
     [("mode", _M["RETURN"]), ("topkind", _FK["PI_BODY_W"]),
      ("rkind_is_prop", 0)]),
    ("cmp_start_ty",
     [("mode", _M["COMPARE"]), ("ty_set", 0)]),
    ("ret_cmp_ty",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_TY"])]),
    ("ret_cmp_ty_w_prop",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_TY_W"]),
      ("rkind_is_prop", 0)]),
    ("ret_cmp_ty_w_notprop",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_TY_W"]),
      ("rkind_not_prop", 0)]),
    ("ret_cmp_app_ty",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_APP_TY"])]),
    ("ret_cmp_app_ty_w_pi",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_APP_TY_W"]),
      ("rkind_is_pi", 0)]),
    ("ret_cmp_app_ty_w_notpi",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_APP_TY_W"]),
      ("rkind_not_pi", 0)]),
    ("ret_cmp_rec_b_build",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_REC_B_BUILD"])]),
    ("ret_cmp_rec_s_build",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_REC_S_BUILD"])]),
    ("ret_cmp_w_r_prop_prop",
     [("mode", _M["RETURN"]), ("topkind", _FK["CMP_W_R"]),
      ("r1kind", _K["PROP"]), ("rkind", _K["PROP"])]),
    # The split's other half (renamed old action).
    ("ret_pi_body_w_ok_type",
     [("mode", _M["RETURN"]), ("topkind", _FK["PI_BODY_W"]),
      ("rkind_is_type", 0)]),
    # Modified rows (req changed by this build).
    ("cmp_start",
     [("mode", _M["COMPARE"]), ("ty_not_set", 0)]),
    ("ret_entry_valid_w_ok",
     [("mode", _M["RETURN"]), ("topkind", _FK["ENTRY_VALID_W"]),
      ("rkind_is_sort", 0)]),
    ("ret_entry_valid_w_err",
     [("mode", _M["RETURN"]), ("topkind", _FK["ENTRY_VALID_W"]),
      ("rkind_not_sort", 0)]),
    ("ret_lam_ty_w_ok",
     [("mode", _M["RETURN"]), ("topkind", _FK["LAM_TY_W"]),
      ("rkind_is_sort", 0)]),
    ("ret_lam_ty_w_err",
     [("mode", _M["RETURN"]), ("topkind", _FK["LAM_TY_W"]),
      ("rkind_not_sort", 0)]),
    ("ret_pi_dom_w_ok",
     [("mode", _M["RETURN"]), ("topkind", _FK["PI_DOM_W"]),
      ("rkind_is_sort", 0)]),
    ("ret_pi_dom_w_err",
     [("mode", _M["RETURN"]), ("topkind", _FK["PI_DOM_W"]),
      ("rkind_not_sort", 0)]),
    ("ret_pi_body_w_err",
     [("mode", _M["RETURN"]), ("topkind", _FK["PI_BODY_W"]),
      ("rkind_not_sort", 0)]),
    ("ret_rec_m_c_ok",
     [("mode", _M["RETURN"]), ("topkind", _FK["REC_M_C"]),
      ("rkind_is_sort", 0)]),
    ("ret_rec_m_c_err",
     [("mode", _M["RETURN"]), ("topkind", _FK["REC_M_C"]),
      ("rkind_not_sort", 0)]),
]


def check_wctrl_rows():
    """Each hand-derived row must match the built W_CTRL column
    (1.0 exactly on its req positions, 0 elsewhere) and bias."""
    pos = {}
    off = 0
    for group, dim in M.FEATURE_GROUPS:
        for i in range(dim):
            pos[(group, i)] = off + i
        off += dim
    assert off == M.FEATURE_DIM
    names = [a[0] for a in M.ACTION_SPECS]
    bad = []
    for name, req in HAND_ROWS:
        if name not in names:
            bad.append((name, "not in ACTION_SPECS"))
            continue
        a = names.index(name)
        col = M.W_CTRL[:, a]
        want = np.zeros(M.FEATURE_DIM)
        for (group, idx) in req:
            want[pos[(group, idx)]] = 1.0
        if not np.array_equal(col, want):
            bad.append((name, "column mismatch: got %s want %s"
                        % (np.where(col > 0.5)[0].tolist(),
                           np.where(want > 0.5)[0].tolist())))
        want_bias = -(len(req) - 0.5)
        if abs(float(M.W_BIAS[a]) - want_bias) > 1e-9:
            bad.append((name, "bias %r want %r"
                        % (float(M.W_BIAS[a]), want_bias)))
    return bad


# ---------------------------------------------------------------------------
# C. The s1 level shift, read from a live PI_BODY frame
# ---------------------------------------------------------------------------

def _raw_pi_body_s1(mat):
    """Raw (shifted) s1 of the topmost PI_BODY frame, or None.
    Reads the ctrl vector directly at the re-derived FR_S1 offset."""
    d = 0
    for i in range(MAX_CTRL):
        if mat.ctrl[i * FRAME_DIM + FR_PRESENT] > 0.5:
            d += 1
    for i in range(d):
        base = i * FRAME_DIM
        kind = FRAME_KINDS[_onehot_idx(
            mat.ctrl[base + FR_KIND:base + FR_KIND + N_FRAME_KINDS],
            "frame kind")]
        if kind == "PI_BODY":
            return _onehot_idx(
                mat.ctrl[base + FR_S1:base + FR_S1 + N_SRC], "PI_BODY s1")
    return None


def check_s1_shift():
    """Impredicative Pi (domain Prop) stores s1 = 0; predicative Pi
    (domain Type 0, whose type is Type 1) stores s1 = 2. The
    impredicative result must be PROP; the predicative check must
    accept (its Pi type is TYPE(1) = TYPE(max(s1-1, j)))."""
    out = []
    check_cases, infer_cases, _ = W.build_cases()
    check_by_name = {n: (t, ty, c) for n, t, ty, c, w in check_cases}
    # Impredicative (Prop domain): the "P -> P : Prop" check case.
    # Its domain is P : Prop, so s1 must be 0 and the check accepts.
    # (The "impredicative Pi infers Prop" infer case has a Type 0
    # domain — its s1 is 2; the impredicative-ness is its Prop
    # codomain, not its domain. Using it for s1=0 was a test error,
    # corrected here.)
    term, ty, ctx = check_by_name["P -> P : Prop"]
    term_db, ty_db, ctx_types = W.convert_case(term, ty, ctx)
    mat = M.MatrixMachine(term_db, ty_db, ctx_types, entry="check")
    seen_s1 = None
    while mat._mode_name() not in ("HALT", "ERROR"):
        s1 = _raw_pi_body_s1(mat)
        if s1 is not None and seen_s1 is None:
            seen_s1 = s1
        mat.step()
    if mat._mode_name() != "HALT":
        out.append(("P -> P : Prop", "did not HALT: %s" % mat._mode_name()))
    elif seen_s1 != 0:
        out.append(("P -> P : Prop", "PI_BODY s1 = %r, want 0" % (seen_s1,)))
    # Predicative: check case, expect s1=2 and accept.
    term, ty, ctx = check_by_name["Π A:Type 0. A -> A : Type 1 (predicative control)"]
    term_db, ty_db, ctx_types = W.convert_case(term, ty, ctx)
    mat = M.MatrixMachine(term_db, ty_db, ctx_types, entry="check")
    seen_s1 = None
    while mat._mode_name() not in ("HALT", "ERROR"):
        s1 = _raw_pi_body_s1(mat)
        if s1 is not None and seen_s1 is None:
            seen_s1 = s1
        mat.step()
    if mat._mode_name() != "HALT":
        out.append(("predicative Pi", "did not HALT: %s" % mat._mode_name()))
    elif seen_s1 != 2:
        out.append(("predicative Pi", "PI_BODY s1 = %r, want 2" % (seen_s1,)))
    return out


# ---------------------------------------------------------------------------
# D. Count reproduction from the dimensions
# ---------------------------------------------------------------------------

def _count_perm_pairs(child):
    """Count valid (row, col) pairs of a ptr permutation, from
    N_SLOTS alone (fresh construction, not the registry)."""
    n = 0
    for i in range(N_SLOTS):
        if child == "left":
            j = 2 * i + 1
        elif child == "right":
            j = 2 * i + 2
        elif child == "parent":
            j = (i - 1) // 2 if i >= 1 else None
        elif child == "rec_base":
            j = 2 * (2 * i + 2) + 1
        elif child == "rec_step":
            j = 2 * (2 * (2 * i + 2) + 2) + 1
        elif child == "rec_target":
            j = 2 * (2 * (2 * i + 2) + 2) + 2
        if j is not None and j < N_SLOTS:
            n += 1
    return n


def check_count():
    """Recompute every registry entry from the dimensions; the total
    must equal count_params(). The two analytic estimates (catch
    resumptions 2500, comparison bits 512) are checked equal to the
    registry, not derived."""
    pred = {}
    pred["ptr left-child permutation"] = _count_perm_pairs("left")
    pred["ptr right-child permutation"] = _count_perm_pairs("right")
    pred["ptr parent permutation"] = _count_perm_pairs("parent")
    pred["ptr rec-base permutation"] = _count_perm_pairs("rec_base")
    pred["ptr rec-step permutation"] = _count_perm_pairs("rec_step")
    pred["ptr rec-target permutation"] = _count_perm_pairs("rec_target")
    pred["ctx shift-down"] = (MAX_CTX - 1) * CTX_SLOT_DIM
    pred["ctx shift-up"] = (MAX_CTX - 1) * CTX_SLOT_DIM
    pred["ctrl shift-down"] = (MAX_CTRL - 1) * FRAME_DIM
    pred["ctrl shift-up"] = (MAX_CTRL - 1) * FRAME_DIM
    pred["wstack shift-down"] = (MAX_WSTACK - 1) * WALK_DIM
    pred["wstack shift-up"] = (MAX_WSTACK - 1) * WALK_DIM
    pred["node-read slot extraction (E_p)"] = N_SLOTS * SLOT_DIM
    pred["node-read sel mux"] = N_SRC * SLOT_DIM
    pred["node-write (write + erase)"] = 2 * N_SLOTS * SLOT_DIM
    pred["register-file per-register gating"] = POOL_SIZE * N_SLOTS * SLOT_DIM
    pred["frame write routing"] = FRAME_DIM
    pred["walk-item write routing"] = WALK_DIM
    pred["ctx slot write routing"] = CTX_SLOT_DIM
    pred["free-stack push/pop routing"] = 2 * POOL_SIZE
    n_sel = MAX_CTRL * 5 + MAX_CTX + 1 + 1 + 2 + MAX_WSTACK * 3 + 1
    pred["liveness OR (live bits)"] = POOL_SIZE * (n_sel + 1)
    pred["fail-path construction"] = (N_FRAME_KINDS * MAX_CTRL + 98
                                     + MAX_PATH_LEN * MAX_CTRL * N_PATH_SEGS)
    pred["eta error-catch construction"] = (4 * MAX_CTRL
                                           + MAX_CTRL * FRAME_DIM // 64 + 2)
    pred["catch resumptions (CMP_TY, CMP_APP_TY)"] = 2500
    pred["comparison bits (idx/depth/level)"] = 512
    # Derived-bit layers: var outer 8 x (MAX_CTX+1), threshold pairs
    # idx<depth over depth 0..MAX_CTX, +1; level max 5 x 4 + 4; six
    # new bits.
    var_outer = 8 * (MAX_CTX + 1)
    var_pairs = sum(min(d, 8) for d in range(MAX_CTX + 1))
    pred["control derived-bit threshold layers"] = (
        var_outer + (var_pairs + 1) + 4 + 3 + 4 + 3 + 12 + 130 + 4 + 3
        + 45 + (5 * 4 + 4) + 6)
    # W_CTRL + bias: sum of req lengths over the specs + one bias each.
    req_total = sum(len(req) for _, _, req in M.ACTION_SPECS)
    pred["control matrix W_CTRL + bias"] = req_total + M.N_ACTIONS
    total, per = M.count_params()
    bad = []
    for name, want in pred.items():
        got = per.get(name, 0)
        if got != want:
            bad.append((name, got, want))
    pred_total = sum(pred.values())
    if pred_total != total:
        bad.append(("TOTAL", total, pred_total))
    return bad, total


# ---------------------------------------------------------------------------
# E. Sealed-file hashes
# ---------------------------------------------------------------------------

SEALED = ["kernel_dt.py", "weights_kernel_dt.py", "matrix_machine_dt.py",
          "test_kernel_dt.py", "test_kernel_dt_nat.py",
          "test_kernel_dt_prop.py", "RULES_DT.md", "WEIGHTS.md",
          "prop-weights-kernel-design.md", "independent_check_prop.py"]


# Recorded baselines (SHA-256, first 12 hex) for the sealed files,
# from the Prop build log (prop-weights-kernel-build-log.md).
# independent_check_prop.py itself is NOT compared: a file cannot
# meaningfully assert its own hash; its hash is recorded in the
# build log instead.
EXPECTED_HASHES = {
    "kernel_dt.py": "ce1650c9c61f",
    "weights_kernel_dt.py": "332eafc4ee58",
    "matrix_machine_dt.py": "05cbc0f17f1d",
    "test_kernel_dt.py": "a21afd3ed343",
    "test_kernel_dt_nat.py": "d40968722040",
    "test_kernel_dt_prop.py": "067f96759965",
    "RULES_DT.md": "2247a1fb0169",
    "WEIGHTS.md": "dc29dda6a7c8",
    "prop-weights-kernel-design.md": "1b59e596c8a2",
}


def check_hashes():
    """SHA-256 of the sealed files, compared against the recorded
    baselines above. kernel_dt.py v0.3 must be unchanged by the
    Prop build: its hash (ce1650c9c61f…) is the new v0.3 baseline —
    the rung-2 seal's 2cf4156b… is the v0.2 baseline, superseded by
    the rung-3 extension, not a change by this build.

    NOTE (2026-11-28, follow-up fix): the original version of this
    check asserted kernel_dt.py's mtime predated the build. That
    heuristic cannot survive a copy: any cp, sync, or git checkout
    refreshes mtimes, so the check failed in every fresh copy of
    the package — including the published repo itself — even
    though every hash matched. The hash comparison replaces it:
    hashes survive copies, mtimes do not."""
    out = {}
    for name in SEALED:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), name)
        with open(path, "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    bad = []
    for name, want in EXPECTED_HASHES.items():
        got = out[name][:12]
        if got != want:
            bad.append(("%s hash %s != recorded baseline %s"
                        % (name, got, want)))
    return bad, out


# ---------------------------------------------------------------------------
# F. RefMachine verdicts vs kernel_dt directly (all 72 cases)
# ---------------------------------------------------------------------------

def check_kernel():
    """Compare the RefMachine's verdict on each case against
    kernel_dt called directly on the class terms (not via the
    recorded expected values in build_cases)."""
    check_cases, infer_cases, defeq_cases = W.build_cases()
    bad = []
    for name, term, ty, ctx, want in check_cases:
        fail = kdt.check_or_fail(ctx or {}, term, ty)
        term_db, ty_db, ctx_types = W.convert_case(term, ty, ctx)
        mfail, m = W.run_ref_check(term_db, ty_db, ctx_types)
        ref_ok = mfail is None
        kern_ok = fail is None
        if ref_ok != kern_ok:
            bad.append((name, "check accept ref=%r kern=%r"
                        % (ref_ok, kern_ok)))
        elif not kern_ok:
            if (tuple(mfail["path"]) != tuple(fail["path"])
                    or mfail["kind"] != fail["kind"]):
                bad.append((name, "check fail ref=%r kern=%r"
                            % (mfail, fail)))
    for name, term, ctx, want in infer_cases:
        kty, kfail = kdt.infer_or_fail(ctx or {}, term)
        term_db, _, ctx_types = W.convert_case(term, None, ctx)
        ty, mfail, m = W.run_ref_infer(term_db, ctx_types)
        if want[0] == "type":
            if mfail is not None or kfail is not None:
                bad.append((name, "infer accept ref fail=%r kern fail=%r"
                            % (mfail, kfail)))
            elif ty != want[1]:
                bad.append((name, "infer type ref=%r want=%r"
                            % (ty, want[1])))
        else:
            if (mfail is None) != (kfail is None):
                bad.append((name, "infer reject ref=%r kern=%r"
                            % (mfail, kfail)))
            elif mfail is not None and (
                    tuple(mfail["path"]) != tuple(kfail["path"])
                    or mfail["kind"] != kfail["kind"]):
                bad.append((name, "infer fail ref=%r kern=%r"
                            % (mfail, kfail)))
    for case in defeq_cases:
        name, ctx, t, u, want = case[:5]
        ty = case[5] if len(case) > 5 else None
        try:
            kgot = kdt.defeq(ctx or {}, t, u, ty=ty)
        except kdt.CheckError as e:
            bad.append((name, "kernel defeq raised %r" % (e,)))
            continue
        t_db, u_db, ctx_types, ty_db = W.convert_defeq(t, u, ctx, ty)
        got, mfail, m = W.run_ref_defeq(t_db, u_db, ctx_types, ty_db=ty_db)
        if mfail is not None or got != kgot or got != want:
            bad.append((name, "defeq ref=%r kern=%r want=%r"
                        % (got, kgot, want)))
    return bad


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_all(verbose=True):
    results = []

    # A. Fresh lockstep on all 72 cases.
    check_cases, infer_cases, defeq_cases = W.build_cases()
    n_lock = 0
    lock_bad = []
    for name, term, ty, ctx, want in check_cases:
        term_db, ty_db, ctx_types = W.convert_case(term, ty, ctx)
        ref = W.RefMachine(term_db, ty_db, ctx_types, entry="check")
        mat = M.MatrixMachine(term_db, ty_db, ctx_types, entry="check")
        ok, why = my_lockstep_run(ref, mat, "check " + name)
        n_lock += 1
        if not ok:
            lock_bad.append(why)
    for name, term, ctx, want in infer_cases:
        term_db, _, ctx_types = W.convert_case(term, None, ctx)
        ref = W.RefMachine(term_db, None, ctx_types, entry="infer")
        mat = M.MatrixMachine(term_db, None, ctx_types, entry="infer")
        ok, why = my_lockstep_run(ref, mat, "infer " + name)
        n_lock += 1
        if not ok:
            lock_bad.append(why)
    for case in defeq_cases:
        name, ctx, t, u, want = case[:5]
        ty = case[5] if len(case) > 5 else None
        t_db, u_db, ctx_types, ty_db = W.convert_defeq(t, u, ctx, ty)
        ref = W.RefMachine(t_db, u_db, ctx_types, entry="defeq",
                           defeq_ty_db=ty_db)
        mat = M.MatrixMachine(t_db, u_db, ctx_types, entry="defeq",
                              defeq_ty_db=ty_db)
        ok, why = my_lockstep_run(ref, mat, "defeq " + name)
        n_lock += 1
        if not ok:
            lock_bad.append(why)
    results.append(("A fresh lockstep %d cases" % n_lock, lock_bad))

    # B. Hand-derived W_CTRL rows.
    results.append(("B W_CTRL rows (%d hand-derived)" % len(HAND_ROWS),
                    check_wctrl_rows()))

    # C. s1 shift.
    results.append(("C s1 level shift", check_s1_shift()))

    # D. Count reproduction.
    count_bad, total = check_count()
    results.append(("D count reproduction (total %d)" % total, count_bad))

    # E. Hashes.
    hash_bad, hashes = check_hashes()
    results.append(("E sealed-file hashes", hash_bad))

    # F. Kernel comparison.
    results.append(("F RefMachine vs kernel_dt (72 cases)",
                    check_kernel()))

    if verbose:
        for label, bad in results:
            print(("PASS  " if not bad else "FAIL  ") + label)
            for b in bad[:5]:
                print("        %r" % (b,))
        print("\nSHA-256 (first 12 hex):")
        for name in SEALED:
            print("  %s: %s" % (name, hashes[name][:12]))
    n_bad = sum(len(bad) for _, bad in results)
    return n_bad, results, hashes


if __name__ == "__main__":
    n_bad, _, _ = run_all()
    raise SystemExit(0 if n_bad == 0 else 1)
