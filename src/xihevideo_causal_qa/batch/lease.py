from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

from .contracts import WorkItem, aware, positive, require, text


@dataclass(frozen=True, slots=True, kw_only=True)
class LeaseRequest:
    owner: str
    capacity: int
    deadline: datetime

    def __post_init__(self):
        require(text(self.owner) and positive(self.capacity), "invalid lease owner/capacity")
        aware(self.deadline)


@dataclass(frozen=True, slots=True)
class ResourceLease:
    lease_id: str
    resource: str
    owner: str
    fence: int
    capacity: int
    expires_at: datetime
    heartbeat_at: datetime
    deadline: datetime
    release_reason: str | None = None
    work_id: str | None = None


@dataclass(frozen=True, slots=True)
class WorkClaim:
    item: WorkItem
    owner: str
    fence: int
    attempt: int
    attempt_id: str
    leases: tuple[ResourceLease, ...]


@dataclass(frozen=True, slots=True)
class CleanupReservation:
    lease: ResourceLease
    state: str
    heartbeat_at: datetime


@dataclass(frozen=True, slots=True)
class RevocationConfirmation:
    lease_id: str
    owner: str
    fence: int
    authority_id: str
    evidence_ref: str
    confirmed_at: datetime

    def __post_init__(self):
        require(all(text(value) for value in (self.lease_id, self.owner, self.authority_id, self.evidence_ref))
                and positive(self.fence), "revocation confirmation requires exact lease identity and authority evidence")
        aware(self.confirmed_at)


class ResourceRevocationAuthority(Protocol):
    def confirm_revocation(self, lease: ResourceLease) -> RevocationConfirmation | None:
        """Return durable evidence only once physical resource use has stopped."""
        ...
