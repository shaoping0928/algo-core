"""Can a learned policy use the first read to stop or choose a second slot?

Slot A contains a selector, B and C contain data. The answer is always the
last item actually read (or abstain). Only the scorer knows the target rule.
Each request has its own three-record working memory and a two-read budget.
"""
from dataclasses import asdict
from itertools import product
import pickle
from random import Random

from core.arch.memory_nodes import MemoryContext, MemoryNode, NodeContext
from core.arch.memory_runtime import MemoryRuntime, OperationCandidate
from core.arch.sequential_decision import SequentialDecisionPolicy


NAMES = ("first.slot", "first.value", "second.slot", "second.value")
KINDS = ("read.0", "read.1", "read.2")
COST = .08
CASES = tuple(product(range(3), repeat=3))
HELD_OUT = tuple((a, b, (a+b) % 3) for a, b in product(range(3), repeat=2))
TRAIN = tuple(row for row in CASES if row not in HELD_OUT)
FIXED = {"fixed_one": (0,), "fixed_two": (0, 1)}


def _target(row):
    a, b, c = row
    return (0, b, c)[a]


class _Request:
    def __init__(self, row, arm):
        self.runtime = MemoryRuntime(3)
        for slot, value in enumerate(row):
            context = MemoryContext(nodes=NodeContext(observed=((0, 0, value),)))
            node = MemoryNode.from_key(slot, "record", (1.,), {}, context=context)
            if self.runtime.write(node).slot != slot:
                raise AssertionError("unexpected register binding")
        self.arm = arm
        self.visible = []
        self.answer = None

    def observe(self):
        seen = {slot for slot, _ in self.visible}
        actions = {kind: (i,) for i, kind in enumerate(KINDS)
                   if i not in seen and (self.arm != "ordered" or i == len(seen))}
        readings = tuple(x for pair in self.visible for x in pair)
        return readings + (-1,) * (len(NAMES) - len(readings)), actions

    def read(self, slot):
        outcome = self.runtime.execute(OperationCandidate.read(slot))
        self.answer = int(outcome.content[0][2])
        # Mask only the information supplied to the policy. If it stops here,
        # the answer and the subsequent reward still use the real read.
        value = -1 if self.arm == "masked" and not self.visible else self.answer
        self.visible.append((slot, value))
        return (value,)

    def issue(self, policy, *, learn=False):
        if self.arm in FIXED:
            for slot in FIXED[self.arm]:
                self.read(slot)
            return None
        return policy.run(self.observe, lambda a: self.read(*a.objects), budget=2, learn=learn)


def _evaluate(arm, policy, examples):
    def counters():
        return dict(samples=0, correct=0, wrong=0, abstained=0, reads=0, paths={})

    all_rows, held_out = counters(), counters()
    for row in CASES:
        request = _Request(row, arm)
        trace = request.issue(policy)
        actual = _target(row)
        answer = request.answer
        reads = request.runtime.bank.hits
        if trace is not None and trace.cost != reads * COST:
            raise AssertionError("charged operations differ from actual register reads")
        path = [KINDS[slot] for slot, _ in request.visible]
        path.append("stop." + (trace.steps[-1].reason if trace else "fixed"))
        route = " ".join(path)
        status = "abstained" if answer is None else "correct" if answer == actual else "wrong"
        totals = (all_rows, held_out) if row in HELD_OUT else (all_rows,)
        for counts in totals:
            counts["samples"] += 1
            counts[status] += 1
            counts["reads"] += reads
            counts["paths"][route] = counts["paths"].get(route, 0) + 1
        if arm == "adaptive" and row[1:] == (2, 1):
            examples.append(dict(input=row, held_out=row in HELD_OUT, actual=actual,
                                 answer=answer, steps=[asdict(s) for s in trace.steps]))
    for counts in (all_rows, held_out):
        counts["cost"] = counts["reads"] * COST
        counts["utility"] = counts["correct"] - counts["cost"]
    return all_rows, held_out


def run_trial(seed=41, *, epochs=100):
    """Hold out nine triples while covering every *pair* during training."""
    rng = Random(seed)
    policies = {arm: SequentialDecisionPolicy(NAMES, KINDS, cost=COST, exploration=.15, seed=seed)
                for arm in ("ordered", "masked", "adaptive")}
    rows = list(TRAIN)
    for _ in range(epochs):
        rng.shuffle(rows)
        for row in rows:
            for arm, policy in policies.items():
                request = _Request(row, arm)
                trace = request.issue(policy, learn=True)
                policy.settle(trace, float(request.answer == _target(row)))

    before = pickle.dumps(policies)
    test, held_out, examples = {}, {}, []
    for arm in (*FIXED, *policies):
        test[arm], held_out[arm] = _evaluate(arm, policies.get(arm), examples)
    if pickle.dumps(policies) != before:
        raise AssertionError("frozen evaluation changed the policy")
    return dict(seed=seed, training_samples=epochs*len(TRAIN), cost_per_read=COST,
                test=test, held_out=held_out, examples=examples)
