"""Facts and rules for RepairMate (first-order, '?x' is a variable).

Only three samples are here, the way the starter code gives 3 or 4. The brief wants AT LEAST 15 rules,
and the domain rules must be your own work. knowledge.md is the source: turn its checks into if-then rules.
Check every rule against the manual or notes before you trust it.
"""
from inference import Rule

FACTS = [
    ("kind", "myfridge", "refrigerator"),      # a sample fact: kind(myfridge, refrigerator)
]

RULES = [
    # Sample 1: a rule with variables.  plugged_in(x) AND mcb_ok(x) AND not powered(x) => call_technician(x)
    Rule(name="S1", head=("call_technician", "?x"),
         body=[("plugged_in", "?x"), ("mcb_ok", "?x"), ("no_power_light", "?x")]),
    # Sample 2: a safety rule.  gas_smell(x) => emergency(x)
    Rule(name="S2", head=("emergency", "?x"), body=[("gas_smell", "?x")]),
    # Sample 3: chaining.  emergency(x) => do_not_use(x)
    Rule(name="S3", head=("do_not_use", "?x"), body=[("emergency", "?x")]),
    # TODO: write at least 12 more rules.
]
