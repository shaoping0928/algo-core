"""Retrieve verified formulas by subexpression, residual or concept on settled facts."""
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from itertools import chain, islice

import numpy as np

from .property_library import PropertyLibrary
from .rule_budget import MAX_RULE_STEPS, rule_steps
from .rule_numeric import numeric_values


def _size(term, emitted=None):
    if not isinstance(term, tuple):
        return 0
    if emitted is not None:
        if term in emitted:
            return 0
        emitted.add(term)
    return 1 + sum(_size(t, emitted) for t in term[1:])


@dataclass(frozen=True)
class _Concept:
    revision: str
    identity: str
    boolean: bool
    term: tuple


def _lower(graph, inputs):
    """Pin observable definitions, never NodeBank's transient column numbers."""
    terms = {}
    for revision, node in graph.nodes.items():
        op, value = node["op"], node["value"]
        args = [terms.get(k) for k in node["children"]]
        if None in args:
            continue
        if op == "input":
            if not 0 <= value < inputs:
                continue
            term = f"x{value}"
        elif op == "action":
            term = ("eq", f"x{inputs}", float(value))
        elif op == "const":
            term = float(value)
        elif op in ("lt", "gt"):
            a, b = args if op == "gt" else reversed(args)
            term = ("not", ("le", a, b))
        elif op == "abs":
            term = ("select", ("le", 0., args[0]), args[0], ("sub", 0., args[0]))
        elif op in ("add", "sub", "mul", "and", "or", "not", "xor"):
            term = (op, *args)
        else:
            continue
        if rule_steps(term) <= MAX_RULE_STEPS:
            terms[revision] = term
    for key in graph.roots:
        if isinstance(terms.get(key), tuple):
            node = graph.nodes[key]
            yield _Concept(key, node["identity"], node["boolean"], terms[key])


def _variants(link, operands):
    """Do not modify the child that identified this extension."""
    if link.index is None:
        # A concept can start a search with a single verified formula.
        # The issued background is the other arm of a conditional read.
        for x, concept in operands:
            if concept is None:
                continue
            if concept.boolean:
                yield ("select", x, link.child, "baseline"), concept
                yield ("select", x, "baseline", link.child), concept
            else:
                for op in ("mul", "add", "sub"):
                    yield (op, link.child, x), concept
        return
    yield link.term, None
    for i, other in enumerate(link.term[1:]):
        if i == link.index:
            continue
        for x, concept in operands:
            if concept is not None and concept.boolean:
                for a, b in ((link.term, link.child), (link.child, link.term)):
                    yield ("select", x, a, b), concept
                continue
            for op, a, b in (("mul", x, other), ("add", x, other),
                             ("sub", x, other), ("sub", other, x)):
                yield (*link.term[:i+1], (op, a, b), *link.term[i+2:]), concept


def _fit_corrections(link, operands, x, baseline, residual):
    """Fit residual magnitudes on the discovery prefix only, including Boolean roots."""
    for term, concept in operands:
        if concept is None:
            continue
        z = np.asarray(numeric_values(term, x, baseline), dtype=float)
        center = z - z.mean()
        norm = np.sum(center * center)
        if not norm > 1e-15:
            continue
        slope = float(np.sum(center * (residual - residual.mean())) / norm)
        bias = float(residual.mean() - slope*z.mean())
        if not np.isfinite([slope, bias]).all() or not slope:
            continue
        if concept.boolean:
            # Both arms must beat the alternative on later observations.
            if np.isfinite(bias + slope):
                yield ("select", term, ("add", link.child, bias + slope),
                       ("add", link.child, bias)), concept
        else:
            yield ("add", link.child, ("add", bias, ("mul", slope, term))), concept


class PropertyMemory:
    """An independent knowledge lifetime and a bounded extra trial cohort.

    Every expression still runs in the recipient's normal kernel. This
    object never assigns credit, changes the observation or grants control.
    """

    def __init__(self, dimensions):
        self.dimensions = dimensions
        self.library = PropertyLibrary()
        self.events = deque(maxlen=512)
        self.concepts = ()
        self.concept_width = None
        self.bindings = OrderedDict()

    def bind_concepts(self, inputs, *graphs):
        """Install the current validated frame and stage roots for future trials."""
        self.concept_width = inputs + 1
        self.concepts = tuple(dict.fromkeys(root for g in graphs if g is not None
                                            for root in _lower(g, inputs)))

    def _operands(self, learner, width, link, turn):
        # Retain a bounded set of successful bindings even after the root
        # leaves the live feature graph. Evidence stays with the local version.
        prior = [c for (w, target, key, _), c in reversed(self.bindings.items())
                 if (w, target, key) == (width, learner.target, link.key)]
        pool = self.concepts if width == self.concept_width else ()
        size = min(learner.width, len(pool))
        identities = {c.identity for c in prior}
        similar = [c for c in pool if c.identity in identities]
        concepts = (similar[:learner.width] + prior[:learner.width]
                    + [pool[(turn*size+i) % len(pool)] for i in range(size)])
        for c in islice(dict.fromkeys(concepts), 2*learner.width):
            yield c.term, c
        count = min(2*learner.width, width)
        for i in range(count):
            yield f"x{(turn*count+i) % width}", None

    def _associated(self, learner, width):
        """Exact versions precede structural relatives. Neither transfers evidence."""
        if self.concept_width != width or not self.concepts:
            return ()
        revisions = {c.revision for c in self.concepts}
        identities = {c.identity for c in self.concepts}
        exact, related = [], []
        for (w, target, key, rev), c in reversed(self.bindings.items()):
            if w == width and target == learner.target and c.identity in identities:
                (exact if rev in revisions else related).append(key)
        return tuple(dict.fromkeys(exact + related))

    def _event(self, learner, action, **fields):
        self.events.append(dict(step=learner.clock, target=learner.target,
                                action=action, **fields))

    def publish(self, learner, items):
        for item in items:
            rule = learner.library.get_rule(*item.source)
            width = len(learner.history[-1].inputs)
            if width > 1 and (width-1) % self.dimensions == 0:
                self.library.remember(item, learner.target, self.dimensions, width)
            if "property" in rule.metadata:
                concept = rule.metadata.get("property_operand")
                origin = rule.metadata["property"]
                if concept is not None:
                    key = width, learner.target, origin["key"], concept.revision
                    self.bindings[key] = concept
                    self.bindings.move_to_end(key)
                    if len(self.bindings) > self.library.capacity:
                        self.bindings.popitem(last=False)
                self._event(learner, "promote", rule_id=rule.rule_id, term=item.term,
                            property=origin.copy(), child_gains=rule.metadata["child_gains"],
                            concept_gains=rule.metadata.get("concept_gains"))

    def observe(self, learner, actual):
        """Called only after all coordinates have passed factual preflight."""
        _, _, _, _, issuer, trials = learner.pending
        decision = (dict(winner=None, contributors=issuer) if isinstance(issuer, tuple)
                    else dict(winner=issuer))
        groups = {}
        for rule, _, value, _ in trials:
            origin = rule.metadata.get("property")
            if origin is None:
                continue
            if rule.status == "candidate":
                rule.metadata["trial_predictions"].append(value)
            groups.setdefault(origin["born"], {})[rule.rule_id] = value
        for born, values in groups.items():
            if len(set(values.values())) > 1:
                self.events.append(dict(step=learner.clock+1, target=learner.target,
                                        action="diverge", born=born, predictions=values,
                                        actual=actual, **decision))

    def _shortlist(self, learner, rows, width):
        turn = learner.clock // learner.interval - 1
        preferred = self._associated(learner, width)
        links = self.library.extensions(self.dimensions, width, learner.target,
                                        limit=2*learner.width, turn=turn, preferred=preferred)
        concepts = self.concepts if self.concept_width == width else ()
        anchors = ()
        if concepts or self.bindings:
            anchors = self.library.concept_anchors(
                self.dimensions, width, learner.target, limit=learner.width,
                turn=turn, preferred=preferred)
        if not links and not anchors:
            return
        x = np.array([list(f.inputs.values()) for f in rows], dtype=float).T
        y = np.array([f.actual for f in rows])
        b = np.array([f.baseline for f in rows])
        # Compete against both the original forecast and the actual local
        # choice. These retrospective losses never enter trial evidence.
        floor = min(np.mean((b-y)**2), np.mean([f.error for f in rows]))
        # Don't re-fit a near-identical coefficient in the middle of its
        # validation window, or displace a newly promoted perfect forecast.
        for r in learner.library.macro_rules():
            if r.status in ("active", "candidate") and "property" in r.metadata:
                z = numeric_values(learner.expressions[r.rule_id], x, b)
                loss = np.mean((z-y)**2)
                if r.status == "active" or r.metadata["property"].get("route") == "concept":
                    floor = min(floor, loss)
        if not floor > 1e-15:
            return
        scored, retry = [], []
        for link in links:
            z = numeric_values(link.child, x, b)
            error = np.mean((z-y)**2)
            if error < floor - 1e-15:
                scored.append((error, link))
            elif np.isfinite(error):
                # A known child can tie the incumbent. A better parent or
                # a matching concept may explain its remaining residual.
                parent = np.mean((numeric_values(link.term, x, b)-y)**2)
                if (error <= floor + 1e-15 or parent < floor or concepts
                        or link.key in preferred):
                    retry.append((link.key not in preferred, min(error, parent), error, link))
        if retry:
            _, _, error, link = min(retry, key=lambda t: t[:3])
            scored.append((error, replace(link, route="residual")))
        for link in anchors:
            z = numeric_values(link.child, x, b)
            error = np.mean((z-y)**2)
            if np.isfinite(error):
                scored.append((error, link))
        blocked = set(learner.expressions.values())
        blocked.update(t for expiry, t in learner.seen if expiry > learner.clock)
        best, predictions = floor, None
        tied = []
        for child_error, link in sorted(scored, key=lambda item: item[0]):
            operands = tuple(self._operands(learner, width, link, turn))
            variants = _variants(link, operands)
            if link.index is None:
                residual = y - numeric_values(link.child, x, b)
                variants = chain(variants, _fit_corrections(link, operands, x, b, residual))
            for term, concept in variants:
                if term in blocked or rule_steps(term) > MAX_RULE_STEPS:
                    continue
                values = numeric_values(term, x, b)
                loss = np.mean((values-y)**2)
                if not loss < min(child_error, floor) or loss > best:
                    continue
                blocked.add(term)
                if loss < best:
                    tied.clear()
                    best, predictions = loss, values
                if (len(tied) < learner.property_slots and (not tied or tied[0][1].child == link.child)
                        and np.array_equal(values, predictions)):
                    tied.append((term, link, concept))
        return tied

    def discover(self, learner):
        if (learner.clock % learner.interval or len(learner.history) < learner.window
                or not any(f.error > 1e-15 for f in learner.history) or learner.defer_proposals()):
            return
        slots = learner.available_slots(properties=True)
        alternate = learner.replaceable_property() if slots == 0 else None
        if slots <= 0 and alternate is None:
            return
        width = len(learner.history[-1].inputs)
        if width <= 1 or (width-1) % self.dimensions:
            return
        with np.errstate(all="ignore"):
            candidates = self._shortlist(learner, list(learner.history), width)
        for term, link, concept in islice(candidates or (), slots or 1):
            rule = learner._compile(term)
            if alternate is not None:
                # Standalone execution stops, but parents can still call this
                # exact version. Restore it if the challenger fails either window.
                learner.library.retire(alternate.rule_id, alternate.version)
                alternate.metadata["paused_by"] = rule.rule_id
                rule.metadata["replaces"] = (alternate.rule_id, alternate.version)
            learner.expressions[rule.rule_id] = term
            origin = dict(key=link.key, source=link.source, coord=link.coord,
                          stored_step=link.stored_step, imported=link.imported,
                          route=link.route,
                          revision=learner.archive.revision, born=learner.clock,
                          concept=concept.revision if concept else None,
                          identity=concept.identity if concept else None, modified=term != link.term)
            rule.metadata.update(property=origin, property_child=link.child,
                                 property_operand=concept, trial_predictions=[])
            if link.index is None:
                # Isolate the concept's contribution from a constant bias
                # estimated on the same past prefix. Freeze both before use.
                offset = sum(f.actual - learner._evaluate(link.child, f)
                             for f in learner.history) / learner.window
                rule.metadata["property_null"] = ("add", link.child, float(offset))
            self._event(learner, "propose", rule_id=rule.rule_id, term=term,
                        property=origin.copy())
