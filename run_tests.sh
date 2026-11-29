#!/bin/sh
# Rungs 1–3 stranger test: every suite, in dependency order.
# compare/battery/hostile rewrite the *.json receipts in place;
# the committed copies are the sealed receipts (rungs 1–2: 2026-11-25;
# rung 3: 2026-11-26). compare_dt_rung3.py is NEVER run here — it
# rewrites sealing-pass-result-rung3.json in place; the committed
# copy is the sealed receipt, asserted below.
# The final step asserts the merged receipts are actually sealed —
# a run that prints PASSED while sealed is False is a failure.
set -e
cd "$(dirname "$0")"
python3 test_kernel_dt.py
python3 test_kernel_dt_nat.py
python3 test_kernel_dt_prop.py
python3 test_kernel_dt_independent.py
python3 compare_dt.py
python3 fuzz_nat.py
python3 fuzz_prop.py
python3 hostile_dt.py
python3 battery_dt.py
python3 merge_seal.py
python3 examples_dt.py
python3 test_repl.py
# Weights kernel (rungs 1–3): RefMachine, substitution circuit, pool
# invariant, MatrixMachine lockstep. The Still floors are measured
# receipts, not re-run here — asserted from
# still-checker-dt-result.json and still-checker-dt-prop-result.json
# below. The Prop independent check IS re-runnable from this package
# (independent_check_prop.py): the rung-2 harness loss is not
# repeated.
python3 weights_kernel_dt.py
python3 test_subst_circuit.py
python3 check_pool_invariant.py
python3 matrix_machine_dt.py
python3 independent_check_prop.py
python3 - <<'EOF'
import json, sys
seal = json.load(open("sealing-pass-result.json"))
checks = [
    ("sealed", seal["seal_verdict"]["sealed"] is True),
    ("no live disagreements", seal["disagreements"] == []),
    ("comparison 43/43", seal["comparison"]["verdict_agreement"] == "43/43"),
    ("failure paths 43/43", seal["comparison"]["failure_path_agreement"] == "43/43"),
    ("battery capture 5/5", seal["adversarial_battery"]["capture"]["verdict_and_path_agreement"] == "5/5"),
    ("hostile 10/10", seal["hostile_read"]["agreements"] == 10),
    ("fuzz 500/500", seal["adversarial_battery"]["fuzz"]["verdict_agreement"] == 500),
]
bad = [name for name, ok in checks if not ok]
if bad:
    print("SEAL CHECK FAILED (rung 1):", bad)
    sys.exit(1)
print("seal check passed (rung 1):", ", ".join(name for name, _ in checks))
seal2 = json.load(open("sealing-pass-result-rung2.json"))
checks2 = [
    ("rung-2 sealed", seal2["seal_verdict"]["sealed"] is True),
    ("rung-2 no disagreements",
     seal2["comparison"]["disagreements"] == []),
    ("rung-2 comparison 67/67",
     seal2["comparison"]["verdict_agreement"] == "67/67"),
    ("rung-2 failure paths 67/67",
     seal2["comparison"]["failure_path_agreement"] == "67/67"),
    ("rung-2 fuzz verdict 300/300",
     seal2["seal_verdict"]["fuzz_nat"]["verdict_agreement"] == "300/300"),
]
bad2 = [name for name, ok in checks2 if not ok]
if bad2:
    print("SEAL CHECK FAILED (rung 2):", bad2)
    sys.exit(1)
print("seal check passed (rung 2):", ", ".join(name for name, _ in checks2))
still = json.load(open("still-checker-dt-result.json"))
checks3 = [
    ("still baseline 1338752", still["baseline"] == 1338752),
    ("still floor pruning-only 49196",
     still["floor_pruning_only"] == 49196),
    ("still floor shared 47687", still["floor_shared"] == 47687),
    ("still batch confirm held",
     still["batch_confirm"]["result"] == "hold"),
    ("still sharing saving 1509", still["sharing_saving"] == 1509),
    ("still 26 entry results", len(still["entry_results"]) == 26),
]
bad3 = [name for name, ok in checks3 if not ok]
if bad3:
    print("STILL CHECK FAILED (weights kernel):", bad3)
    sys.exit(1)
print("still check passed (weights kernel):",
      ", ".join(name for name, _ in checks3))
seal3 = json.load(open("sealing-pass-result-rung3.json"))
checks4 = [
    ("rung-3 sealed", seal3["seal_verdict"]["sealed"] is True),
    ("rung-3 no disagreements",
     seal3["comparison"]["disagreements"] == []),
    ("rung-3 comparison 70/70",
     seal3["comparison"]["verdict_agreement"] == "70/70"),
    ("rung-3 failure paths 70/70",
     seal3["comparison"]["failure_path_agreement"] == "70/70"),
    ("rung-3 independent 80/80",
     seal3["independent_cases"]["verdict_agreement"] == "80/80"),
    ("rung-3 fuzz verdict 300/300",
     seal3["fuzz_prop"]["verdict_agreement"] == "300/300"),
]
bad4 = [name for name, ok in checks4 if not ok]
if bad4:
    print("SEAL CHECK FAILED (rung 3):", bad4)
    sys.exit(1)
print("seal check passed (rung 3):", ", ".join(name for name, _ in checks4))
stillp = json.load(open("still-checker-dt-prop-result.json"))
checks5 = [
    ("still-prop baseline 1487756", stillp["baseline"] == 1487756),
    ("still-prop floor pruning-only 49971",
     stillp["floor_pruning_only"] == 49971),
    ("still-prop floor shared 48252", stillp["floor_shared"] == 48252),
    ("still-prop batch confirm held",
     stillp["batch_confirm"]["result"] == "hold"),
    ("still-prop sharing saving 1719", stillp["sharing_saving"] == 1719),
    ("still-prop 27 entry results", len(stillp["entry_results"]) == 27),
]
bad5 = [name for name, ok in checks5 if not ok]
if bad5:
    print("STILL CHECK FAILED (prop weights kernel):", bad5)
    sys.exit(1)
print("still check passed (prop weights kernel):",
      ", ".join(name for name, _ in checks5))
EOF
echo "ALL RUNG-1 + RUNG-2 + RUNG-3 + WEIGHTS-KERNEL CHECKS PASSED"
