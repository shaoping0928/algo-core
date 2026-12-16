"""An independent consumer of the world's pre-selection observation pool."""
from collections import defaultdict

import numpy as np

from .concepts import ConceptGraph, merge_roots


def _examples(tree, rows, value, world):
    """Whole factual episodes on either side of the world's proposal split."""
    batch = tree.concept_rounds[-1]
    split = batch["validation_start"]
    first, last = tree.frames[batch["start"]], tree.frames[batch["stop"]-1]
    boundary = tree.frames[split]
    valid_from = boundary.episode + int(boundary.step != 0)
    episodes = defaultdict(dict)
    for row in rows:
        if "register_view" in row.state.info:
            raise ValueError("value selection requires factual experience")
        if first.episode + int(first.step != 0) <= row.episode <= last.episode:
            if row.step in episodes[row.episode]:
                raise ValueError("duplicate factual position")
            episodes[row.episode][row.step] = row
    samples = []
    for episode, steps in sorted(episodes.items()):
        if len(steps) != max(steps)+1 or not steps[len(steps)-1].signal.done:
            continue
        target = 0.
        for i in reversed(range(len(steps))):
            r = steps[i]
            if i < len(steps)-1 and r.signal.done:
                raise ValueError("episode continued after terminal")
            target = value._reward(r.signal) + value.gamma*target
            samples.append((episode >= valid_from, r.action, target, r.state.as_array()))
    if not samples:
        return None
    held, actions, targets, states = zip(*samples)
    return (np.array(held), np.array(actions), np.array(targets),
            world.concept_inputs(np.stack(states)))


def _grow_value_roots(graph, incumbent, fit_inputs, seed):
    """Give validated expressions a bounded share of a private proposal graph.

    Inputs are the same observation axes sampled by the shared generator.
    Old revisions can also compose with each other. Never replace an incumbent
    or consult labels, held-out inputs or the world's retained root list.
    """
    old = set(incumbent.roots)
    fresh = [k for k in graph.roots if k not in old]
    budget = min(128, (len(fresh)+3)//4)
    depth = {}
    operands = {False: [], True: []}
    for key, node in graph.nodes.items():
        args = node["children"]
        depth[key] = 1 + max((depth[c] for c in args), default=-1)
        if (key in old or node["op"] == "input" or
                (node["op"] == "gt" and graph.nodes[args[1]]["op"] == "const")):
            if depth[key] < 6:
                operands[node["boolean"]].append(key)

    rng = np.random.default_rng(seed)
    # Round-robin over parents so a small pool cannot be spent on the first.
    parents = [k for k in incumbent.roots if depth[k] < 6]
    menus = []
    for parent in parents:
        boolean = graph.nodes[parent]["boolean"]
        ops = ("and", "or", "xor") if boolean else ("add", "sub", "mul", "lt", "gt")
        menu = [(op, parent, other) for other in operands[boolean] if other != parent
                for op in ops]
        rng.shuffle(menu)
        menus.append(menu)
    added = []
    known = set(graph.roots)
    while len(added) < budget and any(menus):
        for menu in menus:
            if menu and len(added) < budget:
                key = graph.add(*menu.pop())
                if key not in known:
                    known.add(key)
                    added.append(key)
    # Retire constants / exact duplicates on fit rows first. Keep the
    # original order for survivors, including ties in the greedy fit.
    with np.errstate(over="ignore", invalid="ignore"):
        values = graph.evaluate(fit_inputs)
    added = [k for k in added if np.isfinite(values[k]).all() and np.any(values[k] != values[k][0])]

    def signature(key):
        return np.asarray(values[key], dtype=float).tobytes()

    seen = {signature(k) for k in old}
    redundant, remaining = [], []
    for k in fresh:
        sig = signature(k)
        (redundant if sig in seen or np.all(values[k] == values[k][0]) else remaining).append(k)
        seen.add(sig)
    unique_added, added_seen = [], set()
    for k in added:
        sig = signature(k)
        if sig in seen or sig in added_seen:
            continue
        added_seen.add(sig)
        unique_added.append(k)
    added = unique_added
    rng.shuffle(redundant)
    rng.shuffle(remaining)
    retired = set((redundant + remaining)[:len(added)])
    graph.roots = [k for k in graph.roots if k not in retired] + added
    return added, np.column_stack([values[k] for k in graph.roots]).astype(float, copy=False)


def select_value_concepts(pool, incumbent, tree, rows, value, world, capacity, *, recursive=False):
    """Propose on early returns and compare once on later real actions.

    Neither the model that forecasts observations nor its retained roots
    receive a return or any result of this comparison.
    """
    examples = _examples(tree, rows, value, world)
    if examples is None:
        return incumbent, dict(proposed=len(pool.roots), accepted=False)
    return select_observed_columns(pool, incumbent, *examples, obs_dim=world.obs_dim,
                                   ridge=value.ridge, capacity=capacity, recursive=recursive,
                                   seed=tree.concept_rounds[-1]["start"])


def select_observed_columns(pool, incumbent, held, actions, y, inputs, *, obs_dim, ridge, capacity,
                            recursive=False, seed=0):
    """Select a fixed observation basis from actual decisions and their outcomes."""
    report = dict(proposed=len(pool.roots), accepted=False)
    report.update(train=int(sum(~held)), held=int(sum(held)))
    if not held.any() or not (~held).any() or not pool.roots:
        return incumbent, report
    graph = merge_roots(ConceptGraph.restore(pool.snapshot(pool.roots)), incumbent)
    if any(n["op"] == "action" for n in graph.nodes.values()):
        raise ValueError("only observation concepts can become value features")
    # Match the bounded proposal matrix used by the world. Full held-out
    # episodes are scored only after the shortlist is frozen.
    fit = np.flatnonzero(~held)
    if len(fit) > 2048:
        fit = np.random.default_rng(0).choice(fit, 2048, replace=False)
    report["budget"] = len(pool.roots) + capacity
    added = []
    if recursive and incumbent is not None:
        added, columns = _grow_value_roots(graph, incumbent, inputs[fit], seed)
        report["recursive_proposed"] = len(added)
    else:
        columns = graph.columns(inputs[fit])
    report["scored"] = len(graph.roots)
    x = np.column_stack((inputs[:, :obs_dim], np.ones(len(y))))
    if not np.isfinite(columns).all():
        return incumbent, report
    by_action = []
    for action in np.unique(actions):
        mask = actions[fit] == action
        if not mask.any():
            return incumbent, report
        by_action.append((mask, held & (actions == action)))

    # Residualize proposals against the current observation and any
    # earlier selections. Rank by training squared-error reduction.
    chosen = []
    for _ in range(min(capacity, columns.shape[1])):
        gains = np.zeros(columns.shape[1])
        for mask, _ in by_action:
            d = np.column_stack((x[fit][mask], columns[mask][:, chosen]))
            c = columns[mask]
            c = c - d @ (np.linalg.pinv(d) @ c)
            gains += (c.T @ y[fit][mask])**2 / (np.sum(c*c, axis=0)+ridge+1e-12)
        gains[chosen] = 0.
        best = int(np.argmax(gains))
        if not gains[best] > 1e-10:
            break
        chosen.append(best)
    if not chosen:
        return incumbent, report
    candidate = ConceptGraph.restore(graph.snapshot([graph.roots[k] for k in chosen]))

    def score(features):
        design = x if features is None else np.column_stack((x, features.columns(inputs)))
        if not np.isfinite(design).all():
            return float("inf")
        loss = 0.
        for mask, test in by_action:
            if test.any():
                d = design[fit][mask]
                w = np.linalg.lstsq(d, y[fit][mask], rcond=None)[0]
                loss += np.sum((design[test] @ w-y[test])**2)
        return float(loss / held.sum())

    baseline = score(None)
    previous = score(incumbent) if incumbent is not None else baseline
    proposed = score(candidate)
    # Reordering equivalent columns can move a least-squares score by a few
    # ulps. A numerical tie cannot justify replacing a validated expression.
    threshold = min(previous, .99*baseline)
    accepted = bool(proposed < threshold and not np.isclose(
        proposed, threshold, rtol=1e-12, atol=0.))
    report.update(baseline=baseline, previous=previous, candidate=proposed,
                  shortlist=candidate.roots, accepted=accepted)
    if recursive:
        report["recursive_selected"] = sorted(set(added).intersection(candidate.roots))
    return (candidate if accepted else incumbent), report
