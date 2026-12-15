"""RepairMate facts and first-order rules. Variables are written '?x'.
Rules are intentionally conservative and recommend only safe, external checks.
"""
from inference import Rule

FACTS = [
    ("kind", "myfridge", "refrigerator"),
    ("household_appliance", "myfridge"),
]

RULES = [
    Rule(name="R01", head=("call_technician", "?x"), body=[("not_starting", "?x"), ("plugged_in", "?x"), ("mcb_ok", "?x"), ("no_power_light", "?x")]),
    Rule(name="R02", head=("emergency", "?x"), body=[("gas_smell", "?x")]),
    Rule(name="R03", head=("do_not_use", "?x"), body=[("emergency", "?x")]),
    Rule(name="R04", head=("stop_using_and_call", "?x"), body=[("tripping", "?x")]),
    Rule(name="R05", head=("stop_using_and_call", "?x"), body=[("sparking", "?x")]),
    Rule(name="R06", head=("check_user_manual", "?x"), body=[("not_cooling", "?x"), ("appliance", "?x")]),
    Rule(name="R07", head=("check_user_manual", "?x"), body=[("not_heating", "?x"), ("appliance", "?x")]),
    Rule(name="R08", head=("check_user_manual", "?x"), body=[("not_draining", "?x"), ("appliance", "?x")]),
    Rule(name="R09", head=("check_user_manual", "?x"), body=[("not_spinning", "?x"), ("appliance", "?x")]),
    Rule(name="R10", head=("check_user_manual", "?x"), body=[("leaking", "?x"), ("appliance", "?x")]),
    Rule(name="R11", head=("check_user_manual", "?x"), body=[("strange_noise", "?x"), ("appliance", "?x")]),
    Rule(name="R12", head=("check_user_manual", "?x"), body=[("bad_smell", "?x"), ("appliance", "?x")]),
    Rule(name="R13", head=("check_user_manual", "?x"), body=[("low_water_flow", "?x"), ("appliance", "?x")]),
    Rule(name="R14", head=("check_user_manual", "?x"), body=[("no_picture", "?x"), ("appliance", "?x")]),
    Rule(name="R15", head=("safe_power_check", "?x"), body=[("plugged_in", "?x"), ("mcb_ok", "?x")]),
    Rule(name="R16", head=("safe_door_check", "?x"), body=[("door_closed", "?x"), ("appliance", "?x")]),
    Rule(name="R17", head=("water_issue_check", "?x"), body=[("water_supply", "?x"), ("appliance", "?x")]),
    Rule(name="R18", head=("filter_care_check", "?x"), body=[("filter_clean", "?x"), ("appliance", "?x")]),
    Rule(name="R19", head=("remote_check", "?x"), body=[("remote_ok", "?x"), ("appliance", "?x")]),
]
