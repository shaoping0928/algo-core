"""Request-local evidence about what a decision or a study actually used."""
from dataclasses import dataclass
from math import isfinite
from numbers import Real

from .attention_signals import AttentionSignals


@dataclass(frozen=True)
class AttentionConfig:
    """Trace by default. Feedback also makes summaries observable to the policy."""
    width: int = 8
    capacity: int = 256
    feedback: bool = False

    def __post_init__(self):
        if (any(type(v) is not int or v <= 0 for v in (self.width, self.capacity))
                or type(self.feedback) is not bool):
            raise ValueError("expected positive attention bounds and a boolean feedback flag")

    def signals(self):
        return AttentionSignals(self.capacity, self.width)


def _scalar(value):
    return isinstance(value, Real) and isfinite(value)


def _dependencies(term):
    """Name potential inputs, including both arms of an unexecuted branch."""
    if term[0] == "node":
        yield term[1]
    elif term[0] != "const":
        for child in term[1:]:
            if isinstance(child, tuple) and child:
                yield from _dependencies(child)


class AttentionAudit:
    """Staged with the request. No provider, future result or bank is retained."""

    def __init__(self, signals, values, predictions, start):
        self.values = values
        self.width = signals.width
        self.predictions = {} if predictions is None else dict(predictions)
        self.start = start
        self.summary = {}
        self.native = signals.preview(values, predictions=self.predictions, start=start, peaks=self.summary)
        self.events = []
        self.forecast_steps = []
        self.parents = []
        self.writers = {}
        self.summary["native"] = len(self.native)

    def commit(self, signals):
        signals.observe(self.values, predictions=self.predictions, start=self.start)

    def outcome(self, utility, cost, reference, observation):
        """Only a supplied paired reference supports a measured net gain."""
        score = float(utility)
        final = dict(utility=score, cost=cost, paired_gain=None)
        if reference is not None:
            final["paired_gain"] = score - float(reference) - cost
        if type(observation) in (float, int, bool) and isfinite(observation):
            final["observed"] = observation
        self.events[-1]["outcome"] = final
        for event in self.events:
            event["checks"] = []

    def inputs(self, previous):
        # Fixed features, independent of the number and identity of objects.
        # A missing signal stays absent. Current decisions can only observe
        # the effects of completed operations and the last settled request.
        return {**{"runtime.attention." + k: v for k, v in self.summary.items()},
                **{"runtime.attention.previous." + k: v for k, v in previous.items()}}

    def choose(self, options, choice, reason, baselines, rules, visible, offered):
        index = options.index(choice)
        # Compare the greedy ranking against the same options without
        # conditional refinements. Never call an unchosen implementation.
        baseline_choice = None
        if reason == "greedy":
            baseline_choice = max((i for i, b in enumerate(baselines) if b is not None),
                                  key=baselines.__getitem__)
        # A rule may nominate a quiet node even when it has no native score.
        # This sample is bounded independently and never restricts execution.
        learned = {}
        for i, option in enumerate(options):
            terms = [option.rule] if option.rule is not None else []
            if option.kind == "apply":
                terms.append(option.objects[0])
            for term in terms:
                for name in _dependencies(term):
                    if len(learned) < self.width:
                        learned.setdefault(name, i)
            if len(learned) == self.width:
                break
        self.events.append(dict(
            native=self.native if not self.events else (), visible=visible,
            learned=[dict(name=name, option=i) for name, i in learned.items()],
            offered=offered, legal=len(options), choice=index, reason=reason,
            baseline_choice=baseline_choice, policy_reads=rules.get(index, []),
            rule_reads=[dict(option=i, names=names) for i, names in rules.items()],
            applied_reads=[], missing=[], induction=None, checks=[]))

    def finish(self, step, before, after, *, reads=None, spec=None, study=None):
        event = self.events[-1]
        kind = step.action.kind
        ok = kind == "stop" or step.result[0]
        if study is not None:
            event["induction"] = study.summary()
        if reads is not None:
            event["applied_reads"] = sorted(name for name in reads if name in before)
            event["missing"] = sorted(reads - before.keys())
        consumers = set(event["applied_reads"])
        for rule in event["rule_reads"]:
            consumers.update(rule["names"])
        if kind == "stop":
            consumers.add("output")
        if spec is not None:
            # An opaque provider may ignore its declared inputs. Keep these
            # distinct from confirmed node visits in executable expressions.
            event["declared_inputs"] = spec.inputs
            event["declared_outputs"] = spec.outputs
        event["sources"] = {k: self.writers[k] for k in sorted(consumers) if k in self.writers}
        event["success"] = ok
        event["output_changed"] = None
        if ok and kind not in ("learn", "stop"):
            # Attribute only observable changes. Opaque same-valued writes
            # cannot be distinguished from leaving a value untouched.
            for name in tuple(self.writers):
                if not _scalar(after.get(name)):
                    del self.writers[name]
            for name, value in after.items():
                if _scalar(value) and (not _scalar(before.get(name)) or value != before[name]):
                    self.writers[name] = len(self.events) - 1
            if _scalar(after.get("output")):
                event["output_changed"] = self.writers.get("output") == len(self.events) - 1
        self.summary["steps"] = len(self.events)
        self.summary["options"] = event["legal"]
        self.summary["policy_reads"] = len(event["policy_reads"])
        self.summary["applied_reads"] = len(event["applied_reads"])
        self.summary["misses"] = len(event["missing"])
        if study is not None:
            summary = event["induction"]
            self.summary.update(admitted=summary["admitted"], attempts=len(summary["attempts"]),
                                invalid=summary["invalid"], accepted=int(summary["status"] == "accepted"))
            self.summary.pop("validation_gain", None)
            if summary["gain"] is not None:
                self.summary["validation_gain"] = summary["gain"]

    def link(self, sources, trace, stage, batch, key):
        """Link actual term users to the study that installed each rule."""
        sources = dict(sources)
        self.parents = []
        previous = None
        for i, (step, event) in enumerate(zip(trace.steps, self.events)):
            action = step.action
            uses = []
            for option in step.options:
                if option.rule is not None:
                    uses.append(("policy", key(option.kind, option.objects, previous), option.rule))
            uses.extend(("policy", key(action.kind, action.objects, previous), check["term"])
                        for check in event["checks"])
            if action.kind == "apply":
                uses.append(("output", action.objects[0]))
            self.parents.append(tuple(dict.fromkeys(sources[t] for t in uses if t in sources)))
            if action.kind == "learn" and step.result[0]:
                installed = (*action.objects, stage.studies[i])
                if batch is not None:
                    sources[installed] = batch.fact.op("runtime", i)
                else:
                    sources.pop(installed, None)
            previous = action.kind, action.objects
        # Eviction or replacement must not leave an ever-growing index.
        live = {("output", term) for term in stage.expressions}
        live.update(("policy", *pair) for pair in stage.conditions)
        return {k: v for k, v in sources.items() if k in live}

    def feedback(self, trace):
        # One compact receipt for the next request, including effects of
        # earlier operations that the terminal stop itself cannot describe.
        result = dict(self.summary)
        result["steps"] = len(self.events) - 1
        result["cost"] = trace.cost
        result["policy_reads"] = sum(len(e["policy_reads"]) for e in self.events)
        result["applied_reads"] = sum(len(e["applied_reads"]) for e in self.events)
        result["misses"] = sum(len(e["missing"]) for e in self.events)
        result["calls"] = sum(s.action.kind == "call" for s in trace.steps)
        result["failed"] = sum(not e["success"] for e in self.events)
        return result
