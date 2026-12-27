"""A finite rule interpreter for the controlled English in RuleTaker.

Only named entities and one shared variable per rule are supported. Negative
conditions mean that a positive atom could not be derived by any remaining rule.
Explicit negative conclusions are kept separately for consistency checks.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

VARIABLE = "?"
VERBS = {"like", "visit", "see", "eat", "need", "chase"}
VARIABLE_WORDS = {"something", "someone", "they", "it"}
PROPERTIES = tuple(
    [
        "red",
        "kind",
        "big",
        "white",
        "young",
        "blue",
        "cold",
        "nice",
        "green",
        "quiet",
        "round",
        "smart",
        "rough",
        "bald",
        "furry",
    ]
)
ANIMALS = frozenset(
    ["cat", "bear", "cow", "lion", "tiger", "mouse", "squirrel", "rabbit", "dog", "bald_eagle"]
)


class Indeterminate(ValueError):
    """The positive and negative evidence does not determine a consistent solution."""


class Atom(NamedTuple):
    subject: str
    predicate: str
    obj: str = ""


class Literal(NamedTuple):
    atom: Atom
    negated: bool = False


class Rule(NamedTuple):
    index: int
    body: tuple[Literal, ...]
    head: Literal


@dataclass(frozen=True)
class Proof:
    level: int
    rule: Rule


def clean(sentence):
    return (
        " ".join(sentence.lower().split())
        .rstrip(".")
        .replace("the bald eagle", "bald_eagle")
        .replace("the ", "")
    )


def entity(word):
    if word in VARIABLE_WORDS:
        return VARIABLE
    if word not in ANIMALS and not word.isalpha():
        raise ValueError("Invalid entity")
    return word


@lru_cache(maxsize=16384)
def literal(sentence, default=None):
    """Parse a fact, rule term or question, including an elided subject."""
    parts = clean(sentence).split()
    if default and (len(parts) == 1 or parts[0] == "not"):
        parts = [default, "is", *parts]
    if len(parts) < 3:
        raise ValueError(f"Unrecognized clause {sentence!r}")
    subject, *rest = parts
    who = VARIABLE if subject == VARIABLE else entity(subject)
    if rest[0] in ("is", "are"):
        if rest[-1] not in PROPERTIES or rest[1:-1] not in ([], ["not"]):
            raise ValueError(f"Unrecognized property {sentence!r}")
        return Literal(Atom(who, rest[-1]), len(rest) == 3)
    neg = rest[:2] in (["does", "not"], ["do", "not"])
    verb = rest[-2].removesuffix("s")
    if verb not in VERBS or len(rest) != (4 if neg else 2):
        raise ValueError(f"Unrecognized relation {sentence!r}")
    return Literal(Atom(who, verb, entity(rest[-1])), neg)


@lru_cache(maxsize=16384)
def clause(text):
    if text.startswith("if "):
        conditions, conclusion = text[3:].split(" then ")
        first, *others = conditions.split(" and ")
        term = literal(first)
        tail = tuple(literal(part, term.atom.subject) for part in others)
        return (term, *tail), literal(conclusion)
    for pattern in (" people are ", " things are "):
        if pattern in text:
            adjectives, result = text.removeprefix("all ").split(pattern)
            return tuple(literal("someone is " + a) for a in adjectives.split(", ")), literal(
                "someone is " + result
            )
    fact = literal(text)
    if VARIABLE in fact.atom:
        raise ValueError("An initial fact must name an entity")
    return (), fact


def ground(context):
    """Substitute every entity from the original theory into each generic rule."""
    clauses = [clause(s.strip().lower()) for s in context.split(".") if s.strip()]
    if not clauses:
        raise ValueError("Empty theory")
    entities = set()
    for body, head in clauses:
        for term in (*body, head):
            entities.update((term.atom.subject, term.atom.obj))
    domain = sorted(entities - {"", VARIABLE})

    def assign(term, value):
        who, pred, obj = term.atom
        return Literal(
            Atom(value if who == VARIABLE else who, pred, value if obj == VARIABLE else obj),
            term.negated,
        )

    for index, (body, head) in enumerate(clauses, 1):
        if any(VARIABLE in t.atom for t in (*body, head)):
            for value in domain:
                yield Rule(index, tuple(assign(t, value) for t in body), assign(head, value))
        else:
            yield Rule(index, body, head)


def holds(term, known):
    """The closed-world question semantics used in the source dataset."""
    return (Literal(term.atom) in known) != term.negated


def closure(rules, initial, blocked):
    """Derive positive atoms assuming negated tests fail for all blocked atoms."""
    known = initial.copy()
    while True:
        start = len(known)
        for rule in rules:
            if rule.head in known:
                continue
            if all(Literal(t.atom) not in blocked if t.negated else t in known for t in rule.body):
                height = 1 + max((known[t].level for t in rule.body if not t.negated), default=0)
                known[rule.head] = Proof(height, rule)
        if len(known) == start:
            return known


def solve(context):
    """Return a checked proof for each conclusion, without reading a query or label."""
    rules = tuple(ground(context))
    positive = [r for r in rules if r.body and not r.head.negated]
    initial = {r.head: Proof(0, r) for r in rules if not r.body}
    # Alternate optimistic and conservative consequences. This accepts harmless
    # cycles blocked by other conditions, but abstains on ambiguous negation.
    upper = closure(positive, initial, set())
    if any(t.negated for r in positive for t in r.body):
        while True:
            known = closure(positive, initial, upper)
            if known.keys() == upper.keys():
                break
            smaller = closure(positive, initial, known)
            if not smaller.keys() < upper.keys():
                raise Indeterminate("Cycle through a negative condition")
            upper = smaller
    else:
        known = upper
    for rule in rules:
        if rule.head.negated and rule.head not in known and all(holds(t, known) for t in rule.body):
            height = 1 + max((known[t].level for t in rule.body if not t.negated), default=0)
            known[rule.head] = Proof(height, rule)
    if any(t.negated and Literal(t.atom) in known for t in known):
        raise Indeterminate("Contradictory positive and explicit negative conclusions")
    if any(any(not holds(t, known) for t in proof.rule.body) for proof in known.values()):
        raise ValueError("A step has an unsupported premise")
    return known


def describe(term):
    def name(entity):
        return "the " + entity.replace("_", " ") if entity in ANIMALS else entity.capitalize()

    who, predicate, obj = term.atom
    if obj:
        relation = "does not " + predicate if term.negated else predicate + "s"
        return f"{name(who)} {relation} {name(obj)}"
    return f"{name(who)} is {'not ' if term.negated else ''}{predicate}"


def lesson(context, known):
    """Generate explicit derivation steps with no target questions or final answer labels."""
    steps = []
    for term, proof in known.items():
        if proof.level:
            reasons = [
                "no proof of " + describe(Literal(t.atom)) if t.negated else describe(t)
                for t in proof.rule.body
            ]
            steps.append(
                f"From sentence {proof.rule.index}, {' and '.join(reasons)}. Therefore {describe(term)}."
            )
    return f"{context} Here are the deductions. {' '.join(steps)}" if steps else None
