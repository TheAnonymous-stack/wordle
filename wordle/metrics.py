"""
Decision categories (refines the proposal's rule / strategy errors).
The proposal separates "rule errors, guesses that contradict earlier feedback"
from "strategy errors, guesses that are consistent but worse than optimal".
=> every guess that cannot be the answer would be a rule error
but optimal play often uses such guesses on purpose to gather information.

Each scored decision is classified as:

  optimal          Q(s, g) == V(s)
  rule_error       suboptimal and the guess ignores what the feedback already
                   established. It cannot be the answer and its feedback would be
                   identical for every answer still possible (a wasted guess),
                   or it repeats an earlier guess
  strategy_error   any other suboptimal guess, subtype
                     'candidate' if it could still be the answer,
                     'probe'     if it is an informative non-answer
"""


def categorize(d: dict) -> tuple[str, str | None]:
    if d["optimal"]:
        return "optimal", None
    repeated = d["guess"] in [g for g, _ in d.get("history", [])]
    if repeated or d["uninformative"]:
        return "rule_error", None
    return "strategy_error", ("candidate" if d["consistent"] else "probe")
