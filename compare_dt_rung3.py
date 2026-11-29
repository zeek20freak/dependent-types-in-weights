"""Comparison driver for the rung-3 (Prop) sealing pass.

Runs BOTH kernels on the union of the suites, two ways:

1. INTERCEPTED SUITE CASES (the bar): the three suite modules
   (test_kernel_dt.py 20, test_kernel_dt_nat.py 21,
   test_kernel_dt_prop.py 29 = 70 cases) are imported with the
   reference kernel's public entry points wrapped. The wrappers
   record each top-level call (depth-0: calls made by the suite
   itself, not the kernel's internal recursion -- recon showed
   exactly 70 top-level calls, 20/21/29 per suite) and run the
   independent kernel on the same inputs, converted through a
   runtime adapter over the constructors' data layout only. No
   test source is read; the case data flows through the wrappers
   as runtime values. The suite modules behave identically under
   the wrappers (return values and exceptions preserved), so
   their own PASS lines still print.
2. INDEPENDENT CASES: my own cases from
   test_kernel_dt_independent.py (CASES 28 + NAT_CASES 21 +
   MY_PROP_CASES 31 = 80), run on both kernels via named ->
   reference / named -> de Bruijn conversion (run_mine).

Requirement: 100% verdict agreement on the 70 suite cases, and
failure-path agreement on every single-error rejection (path-only
differences on multi-error terms are the documented
frame-dependence -- arg-first here, fn-first there -- as in
rung 2). Any verdict disagreement is a finding, adjudicated
against RULES_DT.md, never papered over.

Writes sealing-pass-result-rung3.json.
"""

import json

import kernel_dt as R
from kernel_dt_independent import (Var, Lam, App, Pi, Type, Prop, Nat,
                                    Zero, Succ, Rec, shift, subst,
                                    normalize, Meter, defeq as my_defeq,
                                    check_or_fail as my_check_or_fail,
                                    infer_or_fail as my_infer_or_fail,
                                    CheckError as MyCheckError)
from test_kernel_dt_independent import (CASES as MY_CASES,
                                         NAT_CASES as MY_NAT_CASES,
                                         MY_PROP_CASES,
                                         translate, translate_ctx,
                                         V, L, A, P, T)

# ------------------------------------------------- adapters (data only)
# Reference term -> named tuples, from the constructors' data
# layout (discovered at runtime via vars() on instances, never
# from kernel source): Var.name, Lam.var/var_type/body,
# App.func/arg, Pi.var/var_type/body, Type.level, Succ.pred,
# Rec.motive/base/step/target; Nat, Zero, Prop are bare. Named
# tuples -> reference terms, the reverse direction.


def ref_to_named(t):
    cls = type(t).__name__
    if cls == "Var":
        return ("var", t.name)
    if cls == "Lam":
        return ("lam", t.var, ref_to_named(t.var_type),
                ref_to_named(t.body))
    if cls == "App":
        return ("app", ref_to_named(t.func), ref_to_named(t.arg))
    if cls == "Pi":
        return ("pi", t.var, ref_to_named(t.var_type),
                ref_to_named(t.body))
    if cls == "Type":
        return ("type", t.level)
    if cls == "Prop":
        return ("prop",)
    if cls == "Nat":
        return ("nat",)
    if cls == "Zero":
        return ("zero",)
    if cls == "Succ":
        return ("succ", ref_to_named(t.pred))
    if cls == "Rec":
        return ("rec", ref_to_named(t.motive), ref_to_named(t.base),
                ref_to_named(t.step), ref_to_named(t.target))
    raise ValueError("unknown reference term %r" % (cls,))


def named_to_ref(t):
    tag = t[0]
    if tag == "var":
        return R.Var(t[1])
    if tag == "lam":
        return R.Lam(t[1], named_to_ref(t[2]), named_to_ref(t[3]))
    if tag == "pi":
        return R.Pi(t[1], named_to_ref(t[2]), named_to_ref(t[3]))
    if tag == "app":
        return R.App(named_to_ref(t[1]), named_to_ref(t[2]))
    if tag == "type":
        return R.Type(t[1])
    if tag == "prop":
        return R.Prop()
    if tag == "nat":
        return R.Nat()
    if tag == "zero":
        return R.Zero()
    if tag == "succ":
        return R.Succ(named_to_ref(t[1]))
    if tag == "rec":
        return R.Rec(named_to_ref(t[1]), named_to_ref(t[2]),
                     named_to_ref(t[3]), named_to_ref(t[4]))
    raise ValueError("unknown named term %r" % (tag,))


def named_ctx_to_ref(ctx_named):
    return {name: named_to_ref(ty) for name, ty in ctx_named.items()}


def ref_ctx_to_named(ctx_ref):
    return {name: ref_to_named(ty) for name, ty in ctx_ref.items()}


def _fail_dict(f):
    """JSON-safe copy of a failure dict (paths are tuples)."""
    if f is None:
        return None
    d = dict(f)
    d["path"] = list(d["path"])
    return d


# ------------------------------------------------------- interception
# The wrappers preserve the originals' behavior exactly (return
# values and exceptions) and, on depth-0 calls only, run the
# independent kernel on the same inputs (converted) and record
# both outcomes. Depth counts reentrant calls: the kernel calls
# its own public entry points internally, and those are not
# suite cases.

_ORIG = {n: getattr(R, n) for n in ("check", "check_or_fail",
                                    "infer_or_fail", "defeq")}
_DEPTH = [0]
_TOP = []  # (suite, entry, args, kwargs, ref_result, ref_raised)
_SUITE = ["rung1"]


def _convert(ctx_ref, term_ref, type_ref=None, ty_ref=None):
    """Reference (ctx, term[, type][, ty]) -> de Bruijn inputs."""
    ctx_named = ref_ctx_to_named(ctx_ref)
    ctx_db, env = translate_ctx(ctx_named)
    term_db = translate(ref_to_named(term_ref), env)
    type_db = (translate(ref_to_named(type_ref), env)
               if type_ref is not None else None)
    ty_db = (translate(ref_to_named(ty_ref), env)
             if ty_ref is not None else None)
    return ctx_db, term_db, type_db, ty_db


def _run_mine(entry, ctx_db, term_db, type_db, ty_db):
    """Run the independent kernel; return (ok, fail) for check /
    infer, or (got, fail) for defeq. A non-CheckError raise is
    recorded as a failure with kind 'raised' (a kernel bug)."""
    meter = Meter()
    try:
        if entry == "check_or_fail":
            fail = my_check_or_fail(ctx_db, term_db, type_db, meter)
            return (fail is None), _fail_dict(fail)
        if entry == "infer_or_fail":
            _, fail = my_infer_or_fail(ctx_db, term_db, meter)
            return (fail is None), _fail_dict(fail)
        if entry == "defeq":
            got = (my_defeq(ctx_db, term_db, type_db, meter, ty=ty_db)
                   if ty_db is not None
                   else my_defeq(ctx_db, term_db, type_db, meter))
            return got, None
        if entry == "check":
            # Bare check: success is no-raise. Not expected at
            # top level (recon: none), but handled if it appears.
            from kernel_dt_independent import check as my_check
            my_check(term_db, type_db, ctx_db, (), meter)
            return True, None
    except MyCheckError as e:
        return False, _fail_dict(e.as_dict())
    except Exception as e:  # noqa: BLE001 - record, don't crash
        return False, {"path": [], "kind": "raised",
                       "expected": None, "actual": None,
                       "message": "%s: %s" % (type(e).__name__, e)}
    raise ValueError("unknown entry %r" % (entry,))


def _wrap(entry):
    fn = _ORIG[entry]

    def w(*args, **kwargs):
        top_level = _DEPTH[0] == 0
        _DEPTH[0] += 1
        try:
            result = fn(*args, **kwargs)
            raised = None
        except Exception as e:  # noqa: BLE001 - re-raised below
            result, raised = None, e
        finally:
            _DEPTH[0] -= 1
        if top_level:
            _TOP.append((_SUITE[0], entry, args, kwargs, result,
                         raised))
        if raised is not None:
            raise raised
        return result

    return w


for _name in _ORIG:
    setattr(R, _name, _wrap(_name))


def _case_name(pass_line):
    """'PASS  <name> (rejected at ...)' -> <name>."""
    line = pass_line
    if line.startswith("PASS  "):
        line = line[len("PASS  "):]
    for marker in (" (rejected at ", " (defeq = "):
        i = line.find(marker)
        if i != -1:
            line = line[:i]
    return line


def _run_intercepted():
    """Import the three suite modules (they execute under the
    wrappers) and build the per-case comparison from the recorded
    top-level calls, zipped with each module's results list."""
    import test_kernel_dt as m1
    _SUITE[0] = "nat"
    import test_kernel_dt_nat as m2
    _SUITE[0] = "prop"
    import test_kernel_dt_prop as m3

    per_case = []
    idx = {"rung1": 0, "nat": 0, "prop": 0}
    names = {"rung1": [_case_name(ok_line) for _, ok_line in m1.results],
             "nat": [_case_name(ok_line) for _, ok_line in m2.results],
             "prop": [_case_name(ok_line) for _, ok_line in m3.results]}
    for suite, entry, args, kwargs, ref_result, ref_raised in _TOP:
        n = idx[suite]
        idx[suite] += 1
        name = names[suite][n] if n < len(names[suite]) else "?%d" % n
        if entry == "check_or_fail":
            ctx_ref, term_ref, type_ref = args[0], args[1], args[2]
            ctx_db, term_db, type_db, _ = _convert(
                ctx_ref, term_ref, type_ref)
            my_ok, my_fail = _run_mine(entry, ctx_db, term_db,
                                       type_db, None)
            if ref_raised is not None:
                ref_ok = False
                ref_fail = {"path": list(
                    getattr(ref_raised, "path", ())),
                    "kind": getattr(ref_raised, "kind", "raised"),
                    "expected": None, "actual": None,
                    "message": str(ref_raised)}
            else:
                ref_fail = _fail_dict(ref_result)
                ref_ok = ref_fail is None
            rec = {"name": name, "suite": suite, "kind": entry,
                   "ref_verdict": ref_ok, "my_verdict": my_ok,
                   "agree": ref_ok == my_ok,
                   "ref_fail": ref_fail, "my_fail": my_fail}
        elif entry == "infer_or_fail":
            ctx_ref, term_ref = args[0], args[1]
            ctx_db, term_db, _, _ = _convert(ctx_ref, term_ref)
            my_ok, my_fail = _run_mine(entry, ctx_db, term_db,
                                       None, None)
            if ref_raised is not None:
                ref_ok = False
                ref_fail = {"path": list(
                    getattr(ref_raised, "path", ())),
                    "kind": getattr(ref_raised, "kind", "raised"),
                    "expected": None, "actual": None,
                    "message": str(ref_raised)}
            else:
                _, ref_fail_raw = ref_result
                ref_fail = _fail_dict(ref_fail_raw)
                ref_ok = ref_fail is None
            rec = {"name": name, "suite": suite, "kind": entry,
                   "ref_verdict": ref_ok, "my_verdict": my_ok,
                   "agree": ref_ok == my_ok,
                   "ref_fail": ref_fail, "my_fail": my_fail}
        elif entry == "defeq":
            ctx_ref, t_ref, u_ref = args[0], args[1], args[2]
            ty_ref = (args[4] if len(args) > 4 else
                      kwargs.get("ty"))
            ctx_db, t_db, u_db, ty_db = _convert(
                ctx_ref, t_ref, u_ref, ty_ref)
            my_got, my_fail = _run_mine(entry, ctx_db, t_db, u_db,
                                        ty_db)
            if ref_raised is not None:
                ref_got = None
                ref_fail = {"kind": "raised",
                            "message": str(ref_raised)}
            else:
                ref_got, ref_fail = ref_result, None
            rec = {"name": name, "suite": suite, "kind": entry,
                   "ref_verdict": ref_got, "my_verdict": my_got,
                   "agree": ref_got == my_got,
                   "ref_fail": ref_fail, "my_fail": my_fail,
                   "threaded": ty_ref is not None}
        elif entry == "check":
            ctx_ref, term_ref, type_ref = args[0], args[1], args[2]
            ctx_db, term_db, type_db, _ = _convert(
                ctx_ref, term_ref, type_ref)
            my_ok, my_fail = _run_mine(entry, ctx_db, term_db,
                                       type_db, None)
            if ref_raised is not None:
                ref_ok = False
                ref_fail = {"path": list(
                    getattr(ref_raised, "path", ())),
                    "kind": getattr(ref_raised, "kind", "raised"),
                    "message": str(ref_raised)}
            else:
                ref_ok, ref_fail = True, None
            rec = {"name": name, "suite": suite, "kind": entry,
                   "ref_verdict": ref_ok, "my_verdict": my_ok,
                   "agree": ref_ok == my_ok,
                   "ref_fail": ref_fail, "my_fail": my_fail}
        else:
            raise ValueError("unknown entry %r" % (entry,))
        rec["path_agree"] = True
        if (rec["kind"] in ("check_or_fail", "infer_or_fail", "check")
                and not rec["ref_verdict"] and not rec["my_verdict"]):
            rec["path_agree"] = (
                tuple(rec["ref_fail"]["path"])
                == tuple(rec["my_fail"]["path"])
                and rec["ref_fail"]["kind"] == rec["my_fail"]["kind"])
        per_case.append(rec)
    return per_case


# ------------------------------------------------------- independent cases

def run_mine(case):
    """Run one of my cases on both kernels (reference kernel via
    named -> reference conversion)."""
    ctx_ref = named_ctx_to_ref(case["ctx"])
    ctx_db, env = translate_ctx(case["ctx"])
    term_db = translate(case["term"], env)
    kind = case["kind"]
    if kind in ("defeq", "defeq_ty"):
        type_db = translate(case["type"], env)
        ty_ref = (named_to_ref(case["ty"]) if kind == "defeq_ty"
                  else None)
        ty_db = (translate(case["ty"], env) if kind == "defeq_ty"
                 else None)
        try:
            if kind == "defeq_ty":
                ref_got = R.defeq(ctx_ref, named_to_ref(case["term"]),
                                  named_to_ref(case["type"]), ty=ty_ref)
            else:
                ref_got = R.defeq(ctx_ref, named_to_ref(case["term"]),
                                  named_to_ref(case["type"]))
            ref_fail = None
        except R.CheckError as e:
            ref_got, ref_fail = None, {"kind": "raised",
                                       "message": str(e)}
        meter = Meter()
        try:
            if kind == "defeq_ty":
                my_got = my_defeq(ctx_db, term_db, type_db, meter,
                                  ty=ty_db)
            else:
                my_got = my_defeq(ctx_db, term_db, type_db, meter)
            my_fail = None
        except MyCheckError as e:
            my_got, my_fail = None, e.as_dict()
        agree = (ref_got == my_got == case["want"])
        return {"name": case["name"], "suite": "mine", "kind": kind,
                "ref_verdict": ref_got, "my_verdict": my_got,
                "want": case["want"], "agree": agree,
                "ref_fail": ref_fail, "my_fail": my_fail,
                "path_agree": True}
    meter = Meter()
    if kind == "infer_reject":
        _, ref_fail = R.infer_or_fail(ctx_ref, named_to_ref(case["term"]))
        _, my_fail = my_infer_or_fail(ctx_db, term_db, meter)
        ref_ok, my_ok = ref_fail is None, my_fail is None
    else:
        type_db = translate(case["type"], env)
        ref_fail = R.check_or_fail(ctx_ref, named_to_ref(case["term"]),
                                   named_to_ref(case["type"]))
        my_fail = my_check_or_fail(ctx_db, term_db, type_db, meter)
        ref_ok, my_ok = ref_fail is None, my_fail is None
    agree = (ref_ok == my_ok)
    path_agree = True
    if not ref_ok and not my_ok:
        path_agree = (tuple(ref_fail["path"]) == tuple(my_fail["path"])
                      and ref_fail["kind"] == my_fail["kind"])
    return {"name": case["name"], "suite": "mine", "kind": kind,
            "ref_verdict": ref_ok, "my_verdict": my_ok, "agree": agree,
            "ref_fail": _fail_dict(ref_fail),
            "my_fail": _fail_dict(my_fail), "path_agree": path_agree}


# ------------------------------------------------------- strategy probe
# Terms on which head-beta whnf and full normalization do visibly
# different amounts of work. (From compare_dt.py; the frame-
# dependence half of the observer measurement.)

def whnf_steps(t, cap=10000):
    steps = 0
    while True:
        if steps > cap:
            raise RuntimeError("whnf fuel exhausted")
        if t[0] == "app":
            f, s = whnf_steps(t[1], cap - steps)
            steps += s
            if f[0] == "lam":
                steps += 1
                t = subst(f[2], 0, t[2])
                continue
            return ("app", f, t[2]), steps
        return t, steps


PROBES = [
    {"name": "redex under a Pi binder (whnf 0, normalize 1)",
     "term": P("x", V("A"), A(L("T", T(0), V("T")), V("B"))),
     "ctx": {"A": T(0), "B": T(0)}},
    {"name": "redex in an argument position (whnf 1, normalize 2)",
     "term": A(L("A", T(0), P("z", V("A"), V("A"))),
               A(L("B", T(0), V("B")), V("C"))),
     "ctx": {"A": T(0), "B": T(0), "C": T(0)}},
    {"name": "redex at the head only (whnf 1, normalize 1)",
     "term": A(L("A", T(0), P("z", V("A"), V("A"))), V("B")),
     "ctx": {"A": T(0), "B": T(0)}},
    {"name": "nested redexes under two binders (whnf 0, normalize 2)",
     "term": P("x", V("A"), P("y", V("B"),
                              A(L("T", T(0), V("T")),
                                A(L("S", T(0), V("S")), V("A"))))),
     "ctx": {"A": T(0), "B": T(0)}},
]


def run_probes():
    out = []
    for probe in PROBES:
        ctx_db, env = translate_ctx(probe["ctx"])
        t = translate(probe["term"], env)
        _, w = whnf_steps(t)
        m = Meter()
        normalize(t, m)
        out.append({"name": probe["name"], "whnf_steps": w,
                    "normalize_steps": m.beta_steps,
                    "differ": w != m.beta_steps})
    return out


if __name__ == "__main__":
    suite_cases = _run_intercepted()
    mine_cases = []
    for case in MY_CASES + MY_NAT_CASES + MY_PROP_CASES:
        mine_cases.append(run_mine(case))
    total = len(suite_cases)
    agreed = sum(1 for c in suite_cases if c["agree"])
    path_agreed = sum(1 for c in suite_cases if c["path_agree"])
    mine_agreed = sum(1 for c in mine_cases if c["agree"])
    mine_path = sum(1 for c in mine_cases if c["path_agree"])
    probes = run_probes()
    for c in suite_cases:
        mark = "PASS " if c["agree"] and c["path_agree"] else "FAIL "
        print("%s[%s/%s] %s: ref=%r mine=%r path_agree=%s" %
              (mark, c["suite"], c["kind"], c["name"], c["ref_verdict"],
               c["my_verdict"], c["path_agree"]))
        if not c["agree"] or not c["path_agree"]:
            print("      ref_fail=%s" % (c["ref_fail"],))
            print("      my_fail=%s" % (c["my_fail"],))
    print("\nsuite verdict agreement: %d/%d" % (agreed, total))
    print("suite failure-path agreement: %d/%d" % (path_agreed, total))
    print("independent cases: verdict %d/%d, paths %d/%d"
          % (mine_agreed, len(mine_cases), mine_path, len(mine_cases)))
    for c in mine_cases:
        if not c["agree"] or not c["path_agree"]:
            print("MINE-FAIL [%s] %s: ref=%r mine=%r" %
                  (c["kind"], c["name"], c["ref_verdict"],
                   c["my_verdict"]))
            print("      ref_fail=%s" % (c["ref_fail"],))
            print("      my_fail=%s" % (c["my_fail"],))
    print("\nstrategy probe (head-beta whnf vs full normalization):")
    for p in probes:
        print("  %s: whnf=%d normalize=%d differ=%s" %
              (p["name"], p["whnf_steps"], p["normalize_steps"],
               p["differ"]))
    result = {
        "comparison": {
            "suite_cases": {
                "rung1": 20, "nat": 21, "prop": 29,
            },
            "total_cases": total,
            "verdict_agreement": "%d/%d" % (agreed, total),
            "verdict_agreed": agreed,
            "failure_path_agreement": "%d/%d" % (path_agreed, total),
            "failure_path_agreed": path_agreed,
            "disagreements": [c for c in suite_cases
                              if not c["agree"]],
            "path_differences": [c for c in suite_cases
                                 if not c["path_agree"]],
            "per_case": suite_cases,
        },
        "independent_cases": {
            "total_cases": len(mine_cases),
            "verdict_agreement": "%d/%d" % (mine_agreed,
                                            len(mine_cases)),
            "verdict_agreed": mine_agreed,
            "failure_path_agreement": "%d/%d" % (mine_path,
                                                 len(mine_cases)),
            "failure_path_agreed": mine_path,
            "disagreements": [c for c in mine_cases
                              if not c["agree"]],
            "path_differences": [c for c in mine_cases
                                 if not c["path_agree"]],
            "per_case": mine_cases,
        },
        "observer_measurement": {
            "verdicts_agree": "%d/%d" % (agreed, total),
            "strategy_probe": probes,
            "note": "Step counts are the frame-dependent half: the "
                    "same term takes different numbers of beta steps "
                    "under head-beta whnf and full normalization.",
        },
    }
    with open("sealing-pass-result-rung3.json", "w") as f:
        json.dump(result, f, indent=2, default=str)
    print("\nwrote sealing-pass-result-rung3.json")
    if agreed != total or path_agreed != total:
        raise SystemExit(1)
