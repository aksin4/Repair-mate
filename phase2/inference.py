"""Small first-order inference engine used by RepairMate.

Terms are tuples, e.g. ("plugged_in", "fridge1"). Variables start with '?'.
backward_chain returns proof dictionaries and uses ask(fact) for unknown leaves.
The ask callback returns True/False when a fact is supplied, or None to pause.
"""
from dataclasses import dataclass, field


@dataclass
class Rule:
    head: tuple
    body: list = field(default_factory=list)
    name: str = ""


def _is_var(term):
    return isinstance(term, str) and term.startswith("?")


def _walk(term, subst):
    while _is_var(term) and term in subst and subst[term] != term:
        term = subst[term]
    return term


def _occurs(var, term, subst):
    term = _walk(term, subst)
    if var == term:
        return True
    if isinstance(term, tuple):
        return any(_occurs(var, item, subst) for item in term)
    return False


def unify(a, b, subst=None):
    """Unify two tuple terms; return a new substitution or None on mismatch."""
    env = dict(subst or {})

    def _unify(x, y):
        x, y = _walk(x, env), _walk(y, env)
        if x == y:
            return True
        if _is_var(x):
            if _occurs(x, y, env):
                return False
            env[x] = y
            return True
        if _is_var(y):
            if _occurs(y, x, env):
                return False
            env[y] = x
            return True
        if isinstance(x, tuple) and isinstance(y, tuple) and len(x) == len(y):
            return all(_unify(i, j) for i, j in zip(x, y))
        return False

    return env if _unify(a, b) else None


def substitute(term, subst):
    if isinstance(term, tuple):
        return tuple(substitute(x, subst) for x in term)
    return _walk(term, subst)


def forward_chain(facts, rules):
    """Return (all_facts, trace); trace contains each newly fired rule and binding."""
    known = set(tuple(f) for f in facts)
    trace = []
    changed = True
    while changed:
        changed = False
        for rule in rules:
            partial = [({}, [])]
            for premise in rule.body:
                next_partial = []
                for env, used in partial:
                    wanted = substitute(premise, env)
                    for fact in tuple(known):
                        merged = unify(wanted, fact, env)
                        if merged is not None:
                            next_partial.append((merged, used + [fact]))
                partial = next_partial
                if not partial:
                    break
            for env, used in partial:
                conclusion = substitute(rule.head, env)
                if conclusion not in known:
                    known.add(conclusion)
                    trace.append({"rule": rule.name, "head": conclusion,
                                  "subst": dict(env), "body": used})
                    changed = True
    return known, trace


def backward_chain(goal, facts, rules, subst=None, ask=None):
    """Prove goal from facts/rules; ask for unknown base facts when needed.

    Returns only complete proof objects: {"subst": ..., "trace": [...]}. The
    callback receives an unresolved ground fact and may return True, False or None.
    """
    known = set(tuple(f) for f in facts)
    active = set()

    def prove(target, env, trace, depth=0):
        if depth > 30:
            return []
        target = substitute(target, env)
        marker = (target, tuple(sorted(env.items())))
        if marker in active:
            return []
        active.add(marker)
        try:
            for fact in tuple(known):
                merged = unify(target, fact, env)
                if merged is not None:
                    return [(merged, trace + [f"fact: {fact}"])]

            results = []
            matched_rule = False
            for rule in rules:
                local = unify(target, rule.head, env)
                if local is None:
                    continue
                matched_rule = True
                branches = [(local, trace)]
                for premise in rule.body:
                    next_branches = []
                    for branch_env, branch_trace in branches:
                        next_branches.extend(prove(substitute(premise, branch_env), branch_env,
                                                   branch_trace, depth + 1))
                    branches = next_branches
                    if not branches:
                        break
                for branch_env, branch_trace in branches:
                    conclusion = substitute(rule.head, branch_env)
                    results.append((branch_env, branch_trace +
                                    [f"{rule.name}: {conclusion} <= {rule.body}"]))
            if not matched_rule and ask is not None:
                negative = ("not_" + target[0],) + tuple(target[1:]) if target else None
                if negative in known:
                    return []
                answer = ask(target)
                if answer is True:
                    known.add(target)
                    return [(env, trace + [f"user confirmed: {target}"])]
                if answer is False:
                    known.add(negative)
            return results
        finally:
            active.discard(marker)

    raw = prove(goal, dict(subst or {}), [])
    out, seen = [], set()
    for env, trace in raw:
        key = (tuple(sorted(env.items())), tuple(trace))
        if key not in seen:
            seen.add(key)
            out.append({"subst": env, "trace": trace})
    return out


# Questions are deliberately limited to safe, observable checks.
QUESTIONS = {
    "plugged_in": "Is the appliance plugged in securely, with dry hands and no visible damage?",
    "mcb_ok": "Is the MCB or fuse still on, with no repeated tripping?",
    "power_light": "Does any power light or display turn on?",
    "no_power_light": "Is the power light or display completely off?",
    "door_closed": "Is the appliance door or lid fully closed?",
    "water_supply": "Is the water supply tap open and water available?",
    "filter_clean": "Has the user-accessible filter been cleaned recently, as described in the manual?",
    "remote_ok": "Have you tried fresh batteries in the remote?",
}


def _fact(pred, appliance):
    return (pred, appliance)


def _detect(text, appliance):
    """Convert explicit user wording into simple ground facts."""
    t = text.lower()
    facts = {_fact("appliance", appliance)}
    patterns = {
        "not_starting": r"not (?:turning|switching) on|won'?t (?:start|turn on)|not starting|no power",
        "not_cooling": r"not cooling|doesn'?t cool|no cooling",
        "not_heating": r"not heating|doesn'?t heat|no heat",
        "not_draining": r"not draining|won'?t drain|water (?:stays|remaining) inside",
        "not_spinning": r"not spinning|won'?t spin",
        "leaking": r"leak(?:ing)?|dripping",
        "tripping": r"tripping|mcb trips|fuse blows",
        "strange_noise": r"noise|noisy|rattl|buzz|grind|vibrat|wobbl",
        "bad_smell": r"smell|odou?r|stink",
        "low_water_flow": r"low (?:water )?flow|not giving water|no water",
        "no_picture": r"sound but no picture|no picture|blank screen",
        "sparking": r"spark|sparking",
    }
    for pred, pattern in patterns.items():
        if __import__("re").search(pattern, t):
            facts.add(_fact(pred, appliance))
    if __import__("re").search(r"\b(yes|yep|yeah|correct|it is)\b", t):
        pass
    if __import__("re").search(r"\bplugged in\b", t) and not __import__("re").search(r"not plugged in|unplugged", t):
        facts.add(_fact("plugged_in", appliance))
    if __import__("re").search(r"\b(unplugged|not plugged in)\b", t):
        facts.add(_fact("not_plugged_in", appliance))
    if __import__("re").search(r"\bdoor (?:is )?closed\b|lid (?:is )?closed", t):
        facts.add(_fact("door_closed", appliance))
    if __import__("re").search(r"\bwater (?:supply )?(?:is )?on\b|tap is open", t):
        facts.add(_fact("water_supply", appliance))
    if __import__("re").search(r"\b(power light|display) (?:is )?on\b", t):
        facts.add(_fact("power_light", appliance))
    if __import__("re").search(r"\b(no power light|display is off|no display)\b", t):
        facts.add(_fact("no_power_light", appliance))
    if __import__("re").search(r"\bmcb (?:is )?on\b|fuse (?:is )?ok", t):
        facts.add(_fact("mcb_ok", appliance))
    return facts


def _appliance_id(text, state):
    import re
    names = [
        (r"washing machine|washer", "washing_machine", "washing machine"),
        (r"fridge|refrigerator|freezer", "refrigerator", "refrigerator"),
        (r"\bac\b|air ?conditioner|aircon", "air_conditioner", "air conditioner"),
        (r"microwave|oven", "microwave", "microwave"),
        (r"geyser|water heater", "geyser", "geyser"),
        (r"ro purifier|water purifier|aquaguard", "ro_purifier", "RO purifier"),
        (r"mixer|mixie|grinder|blender", "mixer", "mixer grinder"),
        (r"induction|cooktop", "induction", "induction cooktop"),
        (r"fan", "fan", "fan"),
        (r"tv|television", "television", "television"),
    ]
    for pattern, ident, label in names:
        if re.search(pattern, text, re.I):
            state["rule_appliance_label"] = label
            return ident
    return state.get("rule_appliance")


def answer_with_rules(text, state):
    """Rule-driven troubleshooting hook. Returns None when no rule applies."""
    import re
    from rules_kb import FACTS, RULES

    # Continue a pending yes/no question before trying to interpret a new query.
    pending = state.get("rule_pending")
    if pending:
        answer = None
        if re.search(r"\b(yes|y|yeah|yep|correct|it is|they are)\b", text, re.I):
            answer = True
        elif re.search(r"\b(no|n|nope|not|it isn't|they aren't)\b", text, re.I):
            answer = False
        if answer is not None:
            appliance = state.get("rule_appliance")
            state.setdefault("rule_facts", set()).add(_fact(pending, appliance) if answer else _fact("not_" + pending, appliance))
            state.pop("rule_pending", None)
            text = state.get("rule_original_query", text)
            if pending == "plugged_in" and answer is False:
                return {"reply": "It sounds like the appliance is not plugged in. Only if the plug, socket and floor are dry and undamaged, connect it normally. If anything is damaged, wet, hot or sparking, do not touch it; contact a qualified technician.",
                        "why": ["Backward chaining asked for plugged_in because the power-check rule requires it.", "You answered no, so the rule did not assume that power was connected."]}
            if pending == "mcb_ok" and answer is False:
                return {"reply": "Do not keep resetting the MCB or replacing the fuse. Leave the appliance off and contact a qualified electrician or the brand's service centre to check the cause.",
                        "why": ["Backward chaining asked whether the MCB or fuse was okay.", "You answered no, so the power-check rule was not treated as proven; repeated tripping needs professional attention."]}
            if pending == "no_power_light" and answer is False:
                return {"reply": "The power light is on, so the appliance is receiving some power but still is not starting. Check only the normal controls and door or lid position; if it still will not start, contact the brand's service centre. Do not open it.",
                        "why": ["Backward chaining checked the no-power-light condition.", "You answered that the light is not off, so the no-power rule was not applied."]}
        else:
            return {"reply": "Please answer yes or no so I can continue: " + QUESTIONS.get(pending, "Is that correct?"),
                    "why": [f"Follow-up: I need to confirm {pending} before applying the rule."]}

    appliance = _appliance_id(text, state)
    if not appliance:
        return None
    state["rule_appliance"] = appliance
    label = state.get("rule_appliance_label", "appliance")
    current = _detect(text, appliance)
    facts = set(FACTS) | set(state.get("rule_facts", set())) | current
    state["rule_facts"] = facts

    goals = [
        ("call_technician", "not_starting"),
        ("check_user_manual", "not_cooling"),
        ("check_user_manual", "not_heating"),
        ("check_user_manual", "not_draining"),
        ("check_user_manual", "not_spinning"),
        ("stop_using_and_call", "tripping"),
        ("stop_using_and_call", "sparking"),
        ("check_user_manual", "leaking"),
        ("check_user_manual", "strange_noise"),
        ("check_user_manual", "bad_smell"),
        ("check_user_manual", "low_water_flow"),
        ("check_user_manual", "no_picture"),
    ]
    selected = next(((goal, symptom) for goal, symptom in goals if _fact(symptom, appliance) in facts), None)
    if not selected:
        return None
    goal_name, symptom = selected
    goal = (goal_name, appliance)
    missing = {"fact": None}

    def ask(fact):
        pred = fact[0]
        if pred in QUESTIONS:
            missing["fact"] = pred
        return None

    # Forward chaining derives every conclusion already supported by the current facts.
    # Backward chaining then proves the requested goal or asks for a missing premise.
    derived_facts, forward_trace = forward_chain(facts, RULES)
    proofs = backward_chain(goal, facts, RULES, ask=ask)
    if missing["fact"]:
        pred = missing["fact"]
        state["rule_pending"] = pred
        state["rule_original_query"] = text
        return {"reply": QUESTIONS[pred],
                "why": [f"Backward chaining is checking {goal_name}({appliance}).",
                        f"A rule needs the fact {pred}({appliance}), which is not known yet, so I asked a follow-up question."]}
    if not proofs:
        return None
    proof = proofs[0]
    trace = proof["trace"]
    explanations = [f"Forward chaining fired {item['rule']}: {item['head']}" for item in forward_trace
                    if item["head"] == goal]
    explanations += [f"Used {line}" for line in trace if line.startswith("R")]
    explanations += [f"Known evidence: {line}" for line in trace if line.startswith(("fact:", "user confirmed:"))]
    if goal_name == "stop_using_and_call":
        reply = ("Stop using the appliance. Do not open it or try to repair electrical parts. "
                 "Repeated tripping or sparking needs a qualified technician. If there is smoke, a burning smell, "
                 "heat, or an active spark, move away and follow the emergency guidance.")
    elif goal_name == "call_technician":
        if _fact("not_plugged_in", appliance) in facts:
            reply = "The appliance appears not to be connected to power. Only if the plug, socket and floor are dry and undamaged, reconnect it normally; otherwise leave it alone and contact a technician."
        else:
            reply = "The appliance is still not starting after the basic power checks. Please contact the brand's service centre or a qualified technician; do not open the appliance."
    else:
        advice = {
            "not_cooling": ("Check that the temperature setting is appropriate and the air vents are not blocked. Avoid frequent door opening."
                            if appliance == "refrigerator" else
                            "Check the cooling mode and temperature setting. Clean only the user-accessible filter as described in the AC manual." if appliance == "air_conditioner" else
                            "Check the selected mode and setting, and consult the user manual for model-specific checks."),
            "not_heating": "Check the selected mode and setting, and consult the user manual for model-specific checks. Do not open the appliance.",
            "not_draining": "Check the user-accessible drain filter and hose only as described in the manual, with the appliance switched off and unplugged.",
            "not_spinning": "Check that the load is balanced and the door or lid is properly closed. Follow the manual; do not force the door.",
            "leaking": "Stop the appliance and keep water away from plugs and sockets. If water is near electrical parts, do not touch the appliance; call a technician.",
            "strange_noise": "Stop using it if the noise is sudden, severe, or accompanied by heat or a burning smell. Check only for obvious external obstruction; otherwise call a technician.",
            "bad_smell": "Stop using it if the smell is burning or electrical. For ordinary odours, follow the cleaning instructions in the appliance manual; do not open the unit.",
            "low_water_flow": "Check that the water supply is available and follow the manual for cleaning user-accessible filters. Contact service if flow remains low.",
            "no_picture": "Check the input/source and restart the TV normally. If the screen remains blank, contact the manufacturer's service centre.",
        }
        reply = advice.get(symptom, "Check the user manual and contact a qualified technician if the issue continues.")
    return {"reply": reply, "why": explanations or [f"Backward chaining proved {goal_name}({appliance}) from the available facts."]}
