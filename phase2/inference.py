"""Inference engine for RepairMate: YOUR part of the assignment.

The brief says unify(), forward_chain() and backward_chain() must be written by you, so they are
empty on purpose. Each one has a comment saying what it must do, plus sample inputs and outputs.
engine.py already calls answer_with_rules() first and falls back to the TF-IDF notes if it returns None.
"""
from dataclasses import dataclass, field


@dataclass
class Rule:
    """head <= body[0] AND body[1] AND ...   Terms are tuples: ('plugged_in', '?x'). '?x' is a variable."""
    head: tuple
    body: list = field(default_factory=list)
    name: str = ""          # e.g. "R3". Used when explaining "Why?"


def unify(a, b, subst):
    """Match two terms and return the extended substitution, or None if they cannot match.

    TODO (you write this):
      unify(('cool_ok', '?x'), ('cool_ok', 'fridge1'), {})        -> {'?x': 'fridge1'}
      unify(('cool_ok', 'fridge1'), ('cool_ok', 'fridge1'), {})   -> {}
      unify(('cool_ok', 'ac1'), ('cool_ok', 'fridge1'), {})       -> None
      unify(('p', '?x', '?x'), ('p', 'a', 'b'), {})               -> None
    """
    raise NotImplementedError("write unify()")


def forward_chain(facts, rules):
    """Start from known facts, fire every rule whose body is satisfied, repeat until nothing new appears.

    TODO (you write this). Return (all_facts, trace) where trace lists, level by level,
    which rule fired with which substitution, so you can draw the forward chaining tree.
    """
    raise NotImplementedError("write forward_chain()")


def backward_chain(goal, facts, rules, subst=None, ask=None):
    """Start from the question and work back to facts.

    TODO (you write this). Suggested shape:
      - yield each substitution that proves `goal`
      - if a needed fact is neither known nor derivable, call ask(fact) so the bot can ask the user
        a follow-up question, e.g. "Is the fridge plugged in?"
      - keep a proof trace for the "Why?" answer
    """
    raise NotImplementedError("write backward_chain()")


def answer_with_rules(text, state):
    """Hook called by engine.respond().

    Return None to let the TF-IDF notes answer.
    Otherwise return {"reply": "...", "why": ["R3: ...", "fact: ..."]} and engine.py will show
    the reply and remember `why` so a later "Why?" prints it. If you need information from the user,
    put your question in "reply" and store what you are waiting for in state["pending"].
    """
    return None
