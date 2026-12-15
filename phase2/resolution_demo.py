# Resolution proof demonstration for RepairMate

def resolve(clause1, clause2):
    """
    Resolves two clauses when one contains a literal
    and the other contains its negation.
    """
    for literal in clause1:
        if literal.startswith("NOT "):
            opposite = literal[4:]
            if opposite in clause2:
                return (set(clause1) - {literal}) | (set(clause2) - {opposite})

        elif "NOT " + literal in clause2:
            opposite = "NOT " + literal
            return (set(clause1) - {literal}) | (set(clause2) - {opposite})

    return None


# YES example:
# Fact: gas_smell(myfridge)
# Rule: gas_smell(myfridge) -> emergency(myfridge)
# Goal: emergency(myfridge)

print("===== YES PROOF =====")

clause1 = {"NOT gas_smell(myfridge)", "emergency(myfridge)"}
clause2 = {"gas_smell(myfridge)"}

result = resolve(clause1, clause2)
print("Resolved clause:", result)

if result == {"emergency(myfridge)"}:
    print("YES: emergency(myfridge) is supported.")


# NO example:
# No gas_smell(myfridge) fact is available.

# NO example:
# Rule: gas_smell(myfridge) -> emergency(myfridge)
# Goal: emergency(myfridge)
# Assume the negation of the goal.

print("\n===== NO PROOF =====")

clause1 = {"NOT gas_smell(myfridge)", "emergency(myfridge)"}
clause2 = {"NOT emergency(myfridge)"}

result = resolve(clause1, clause2)
print("First resolution:", result)

# No gas_smell fact is available to resolve the remaining literal.
print("Remaining clause:", result)
print("Result: UNKNOWN — the goal cannot be proved from the available facts.")