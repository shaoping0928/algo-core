"""Episode-level permission to use factual world rules during search."""
from copy import deepcopy

from .control_review import review_control


class WorldRuleReview:
    """Keep forecast evidence independent of the authority to steer a plan."""

    def __init__(self):
        # Signal heads are optional, so their version cannot identify a fit.
        self.version = 0
        self.approved_version = self.reviewed_version = self.trial_version = None
        self.intervened = False
        self.last_review = None

    def allowed(self):
        return self.version in (self.approved_version, self.trial_version)

    def review(self, learners, worlds, run_world, *, seed_base, pairs_per_window, confidence):
        version = self.version
        if self.reviewed_version == version:
            raise RuntimeError("this world model version has already been reviewed")
        active = [next(r.ranked_expressions(), None) for r in learners]
        if not any(active):
            return dict(version=version, approved=False, reason="no_verified_rule", windows=[], ledger=[])

        def reserve(start, count):
            worlds.reserve(start, count)
            self.reviewed_version = version
            self.approved_version = None

        def rollout(seed, enabled):
            self.trial_version = version if enabled else None
            try:
                return run_world(seed)
            finally:
                self.trial_version = None
                self.intervened = False

        result = review_control(rollout, seed_base=seed_base, pairs_per_window=pairs_per_window,
                                confidence=confidence, reserve=reserve)
        result.update(version=version, active=active)
        self.last_review = deepcopy(result)
        if result["approved"]:
            self.approved_version = version
        return result
