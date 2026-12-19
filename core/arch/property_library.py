"""Long-lived, verified subexpressions as keys into arithmetic rule templates."""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from numbers import Real

from .memory_nodes import MemoryGraph
from .rule_archive import _arithmetic
from .rule_sharing import _decode, encode_term


def _digest(parts):
    data = json.dumps(parts, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode()).hexdigest()


def _layout(coord, dim, width):
    if (any(type(v) is not int for v in (coord, dim, width))
            or not 0 <= coord < dim or width < 2 or (width - 1) % dim):
        raise ValueError("expected whole observation blocks followed by one action")


@dataclass(frozen=True)
class Extension:
    key: str
    child: tuple
    term: tuple
    index: int | None
    source: tuple
    coord: int
    stored_step: int
    imported: bool
    route: str = "child"


@dataclass(frozen=True)
class _Rule:
    source: tuple
    coord: int
    dim: int
    width: int
    revision: int
    stored_step: int
    term: tuple

    def record(self):
        return dict(vars(self), source=list(self.source), term=encode_term(self.term))

    @classmethod
    def read(cls, data):
        if not isinstance(data, dict) or data.keys() != cls.__annotations__.keys():
            raise ValueError("invalid property record")
        _layout(data["coord"], data["dim"], data["width"])
        source = data["source"]
        if (not isinstance(source, list) or len(source) != 2
                or not isinstance(source[0], str) or not source[0]
                or type(source[1]) is not int or source[1] < 1
                or type(data["revision"]) is not int or data["revision"] < 0
                or type(data["stored_step"]) is not int or data["stored_step"] < 1):
            raise ValueError("invalid verified rule identity")
        term = _decode(data["term"], data["width"])
        if not isinstance(term, tuple) or not _arithmetic(term):
            raise ValueError("expected an arithmetic rule")
        return cls(**dict(data, source=tuple(source), term=term))

    @property
    def key(self):
        return _digest(tuple(vars(self).values()))

    def match(self, term):
        return self.coord, self.dim, self.width, _digest(term)

    def bind(self, target, dim, width, *, imported):
        if not imported and (target, dim, width) == (self.coord, self.dim, self.width):
            return self.term

        def visit(term):
            if isinstance(term, tuple):
                return (term[0], *(visit(child) for child in term[1:]))
            if isinstance(term, float) or term == "baseline":
                return term
            slot = int(term[1:])
            if slot == self.width - 1:
                return f"x{width - 1}"
            lag, coord = divmod(slot, self.dim)
            if coord != self.coord or lag * dim + target >= width - 1:
                raise ValueError("no matching observation role")
            return f"x{lag * dim + target}"

        return visit(self.term)


class PropertyLibrary:
    """Keep local proofs and imported complete links separate.

    The graph is a bounded, rebuildable view. Its integer addresses are
    private to one build. Persistent references use exact content digests.
    """

    def __init__(self, capacity=256):
        if type(capacity) is not int or capacity < 2:
            raise ValueError("need room for a property and an extension")
        self.capacity = capacity
        self._rules = {}
        self._local = set()
        self._imports = {}
        self.graph = MemoryGraph()

    def remember(self, item, coord, dim, width):
        """Register a verified local expression, with no reference to its live rule."""
        if (item.source_target is not None or item.source_frame is not None
                or item.output is not Real or any(kind is not Real for _, kind in item.slots)
                or not _arithmetic(item.term)):
            return False
        record = _Rule(item.source, coord, dim, width, item.revision, item.stored_step, item.term)
        rule = _Rule.read(record.record())
        key = rule.key
        if key in self._local:
            return False
        self._local.add(key)
        self._rules[key] = rule
        self._build()
        return True

    def _build(self):
        # Evict whole versions. Imported endpoints have no independent local
        # proof, so retire them as soon as their last link disappears.
        while len(self._rules) > self.capacity:
            oldest = next(iter(self._rules))
            del self._rules[oldest]
            self._local.discard(oldest)
        self._imports = {pair: None for pair in self._imports
                         if pair[0] in self._rules and pair[1] in self._rules
                         and not (pair[0] in self._local and pair[1] in self._local)}
        keep = self._local.union(k for a, b, _ in self._imports for k in (a, b))
        self.graph = MemoryGraph()
        nodes = {}
        roots = defaultdict(list)
        for key in tuple(self._rules):
            if key not in keep:
                del self._rules[key]
                continue
            rule = self._rules[key]
            nodes[key] = self.graph.add("rule", value=dict(key=key, term=rule.term))
            if key in self._local:
                roots[rule.match(rule.term)].append(key)
        # Resolve both insertion orders. An imported child must never finish
        # a different donor's unverified relationship.
        for key, rule in self._rules.items():
            if key not in self._local:
                continue
            for index, child in enumerate(rule.term[1:]):
                if isinstance(child, tuple):
                    for prop in roots[rule.match(child)]:
                        if self._rules[prop].source != rule.source:
                            nodes[prop].links.append((f"extension:{index}", nodes[key].id))
        for prop, key, index in self._imports:
            nodes[prop].links.append((f"extension:{index}", nodes[key].id))

    def _links(self):
        for node in self.graph.nodes:
            for label, address in node.links:
                yield node.value["key"], self.graph.get(address).value["key"], int(label.split(":")[1])

    def concept_anchors(self, dim, width, target, *, limit, turn, preferred=()):
        """A verified local formula can host a concept without a verified parent."""
        _layout(target, dim, width)
        keys = [k for k, r in self._rules.items()
                if k in self._local and (r.dim, r.width, r.coord) == (dim, width, target)]
        if not keys:
            return ()
        offset = turn % len(keys)
        known = [k for k in preferred if k in keys][:max(1, limit//2)]
        keys = list(dict.fromkeys(known + keys[offset:] + keys[:offset]))
        result = []
        for k in keys[:limit]:
            r = self._rules[k]
            result.append(Extension(k, r.term, r.term, None, r.source, r.coord,
                                    r.stored_step, False, "concept"))
        return tuple(result)

    def extensions(self, dim, width, target, *, limit=12, turn=0, preferred=()):
        """Rotate over compatible bindings without changing graph state."""
        _layout(target, dim, width)
        if any(type(v) is not int or v < 0 for v in (limit, turn)):
            raise ValueError("expected a non-negative limit and turn")
        if not limit:
            return ()
        compatible, bound = [], {}
        for prop, key, index in self._links():
            imported = prop not in self._local or key not in self._local
            if (key, imported) not in bound:
                try:
                    bound[key, imported] = self._rules[key].bind(target, dim, width, imported=imported)
                except ValueError:
                    bound[key, imported] = None
            if bound[key, imported] is not None:
                compatible.append((prop, key, index, imported))
        if len(compatible) > limit:
            start = turn * limit % len(compatible)
            rotated = compatible[start:] + compatible[:start]
            if preferred:
                by_key = {_digest(pair[:3]): pair for pair in compatible}
                # Keep at least half of the scan for unfamiliar links.
                known = [by_key[k] for k in preferred if k in by_key][:max(1, limit//2)]
                rotated = list(dict.fromkeys(known + rotated))
            compatible = rotated[:limit]
        result = []
        for prop, key, index, imported in compatible:
            parent = self._rules[key]
            term = bound[key, imported]
            step = max(self._rules[prop].stored_step, parent.stored_step)
            result.append(Extension(_digest([prop, key, index]), term[index+1], term,
                                    index, parent.source, parent.coord, step, imported))
        return tuple(result)

    def merge(self, other_library):
        """Import complete, portable syntax only. Source clocks are provenance."""
        if other_library is self:
            return 0
        if not isinstance(other_library, PropertyLibrary):
            raise TypeError("expected a property library")
        # Rebuild from validated, detached records. In-memory graph addresses
        # and mutable link lists do not cross the library boundary.
        donor = PropertyLibrary.restore(other_library.snapshot())
        # Choose complete links before eviction. Reimporting a large donor
        # into a smaller library must not rotate between displaced endpoints.
        selected, keys = [], set()
        for pair in reversed(tuple(donor._links())):
            prop, key, _ = pair
            if (prop in self._local and key in self._local) or len(keys | {prop, key}) > self.capacity:
                continue
            parent = donor._rules[key]
            try:
                parent.bind(parent.coord, parent.dim, parent.width, imported=True)
            except ValueError:
                continue
            selected.append(pair)
            keys.update((prop, key))
        count = sum(pair not in self._imports for pair in selected)
        if count:
            for k in donor._rules:
                if k in keys:
                    self._rules.pop(k, None)
                    self._rules[k] = donor._rules[k]
            self._imports.update(dict.fromkeys(reversed(selected)))
            self._build()
        return count

    def summary(self):
        return dict(nodes=len(self.graph), capacity=self.capacity,
                    properties=sum(bool(n.links) for n in self.graph.nodes),
                    extensions=sum(len(n.links) for n in self.graph.nodes),
                    imported=len(self._imports))

    def snapshot(self):
        """A local continuation checkpoint. Use merge for another system."""
        return dict(version=1, capacity=self.capacity,
                    rules=[[k, r.record(), k in self._local] for k, r in self._rules.items()],
                    imports=[list(pair) for pair in self._imports])

    @classmethod
    def restore(cls, snapshot):
        if (not isinstance(snapshot, dict)
                or set(snapshot) != {"version", "capacity", "rules", "imports"}
                or type(snapshot["version"]) is not int or snapshot["version"] != 1):
            raise ValueError("invalid property checkpoint")
        library = cls(snapshot["capacity"])
        rows, imports = snapshot["rules"], snapshot["imports"]
        if not isinstance(rows, list) or len(rows) > library.capacity or not isinstance(imports, list):
            raise ValueError("invalid property graph size")
        for row in rows:
            if not isinstance(row, list) or len(row) != 3:
                raise ValueError("invalid property node")
            key, data, local = row
            rule = _Rule.read(data)
            if key != rule.key or key in library._rules or type(local) is not bool:
                raise ValueError("invalid property node identity")
            library._rules[key] = rule
            if local:
                library._local.add(key)
        for pair in imports:
            if (not isinstance(pair, list) or len(pair) != 3 or type(pair[2]) is not int
                    or not all(isinstance(k, str) and k in library._rules for k in pair[:2])):
                raise ValueError("invalid property link")
            prop, key, index = pair
            child, parent = library._rules[prop], library._rules[key]
            if (not 0 <= index < len(parent.term) - 1 or child.source == parent.source
                    or parent.match(parent.term[index+1]) != child.match(child.term)
                    or tuple(pair) in library._imports):
                raise ValueError("wrong subexpression for property link")
            parent.bind(parent.coord, parent.dim, parent.width, imported=True)
            library._imports[tuple(pair)] = None
        library._build()
        if len(library._rules) != len(rows):
            raise ValueError("unlinked imported rule")
        return library
