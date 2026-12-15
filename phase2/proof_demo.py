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