from rules_kb import FACTS, RULES
from inference import forward_chain, backward_chain

# Example user-provided fact
facts = set(FACTS)
facts.add(("gas_smell", "myfridge"))

# FORWARD CHAINING
all_facts, forward_trace = forward_chain(facts, RULES)

print("\n===== FORWARD CHAINING =====")
for item in forward_trace:
    print("Rule:", item["rule"])
    print("Conclusion:", item["head"])
    print("Substitution:", item["subst"])
    print("Premises:", item["body"])
    print("----------------------")

# BACKWARD CHAINING
goal = ("do_not_use", "myfridge")

proofs = backward_chain(goal, facts, RULES)

print("\n===== BACKWARD CHAINING =====")
if proofs:
    for proof in proofs:
        print("Goal:", goal)
        print("Substitution:", proof["subst"])
        for step in proof["trace"]:
            print(step)
else:
    print("Goal could not be proved.")
# EXAMPLE 2: TRIPPING
facts2 = set(FACTS)
facts2.add(("tripping", "myfridge"))

all_facts2, trace2 = forward_chain(facts2, RULES)

print("\n===== FORWARD PROOF 2 =====")
for item in trace2:
    print(item)

goal2 = ("stop_using_and_call", "myfridge")
proofs2 = backward_chain(goal2, facts2, RULES)

print("\n===== BACKWARD PROOF 2 =====")
for proof in proofs2:
    print(proof)


# EXAMPLE 3: SPARKING
facts3 = set(FACTS)
facts3.add(("sparking", "myfridge"))

all_facts3, trace3 = forward_chain(facts3, RULES)

print("\n===== FORWARD PROOF 3 =====")
for item in trace3:
    print(item)

goal3 = ("stop_using_and_call", "myfridge")
proofs3 = backward_chain(goal3, facts3, RULES)

print("\n===== BACKWARD PROOF 3 =====")
for proof in proofs3:
    print(proof)