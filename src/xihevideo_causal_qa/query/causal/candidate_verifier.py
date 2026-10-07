from dataclasses import dataclass, field


@dataclass(slots=True)
class VerificationBudget:
    limit: int
    candidate_ids: set[str] = field(default_factory=set)
    fallback_used: bool = False

    @property
    def used(self):
        return len(self.candidate_ids)

    def schedule(self, candidate_id):
        if candidate_id in self.candidate_ids or self.used >= self.limit:
            return False
        self.candidate_ids.add(candidate_id)
        return True

    def use_fallback(self):
        if self.fallback_used:
            return False
        self.fallback_used = True
        return True
