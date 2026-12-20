"""Pure cleanup coordination decisions. The storage adapter must atomically CAS each accepted result."""
from string import hexdigits

FREE, CLAIMED, BACKED_UP, RESTORED, PLANNED, APPLYING, NEEDS_REPAIR = range(7)
CLAIM, BACKUP, VERIFY, PLAN, APPLY, COMPLETE, FAIL, REPAIR, RELEASE, RENEW = range(1, 11)
REJECT = 255
MAX = (1 << 64) - 1


def valid_digest(digest):
    return type(digest) is str and len(digest) == 64 and all(c in hexdigits[:16] for c in digest)


def decide(target, requested_target, owner, actor, generation, expected_generation,
           phase, expected_phase, action, now, expires, new_expires,
           digest, restored_digest, size, restored_size):
    """Return next phase, or 255 for rejection. Zero is a successful release or completion."""
    for word in (target, requested_target, owner, actor, generation, expected_generation,
                 now, expires, new_expires, size, restored_size):
        if type(word) is not int or not 0 <= word <= MAX:
            return REJECT
    for code in (phase, expected_phase, action):
        if type(code) is not int or not 0 <= code <= 255:
            return REJECT
    for value in (digest, restored_digest):
        if type(value) is not str or (value and not valid_digest(value)):
            return REJECT
    if not (target and target == requested_target and actor and generation == expected_generation
            and generation < MAX and phase == expected_phase):
        return REJECT
    early = CLAIMED <= phase <= PLANNED
    if action == CLAIM:
        available = (phase == FREE and owner == 0) or (early and owner != 0 and expires <= now)
        return CLAIMED if available and now < new_expires else REJECT
    if actor != owner:
        return REJECT
    if phase == APPLYING:
        return {COMPLETE: FREE, FAIL: NEEDS_REPAIR}.get(action, REJECT)
    if phase == NEEDS_REPAIR:
        return CLAIMED if action == REPAIR and now < new_expires else REJECT
    if not early or now >= expires:
        return REJECT
    if action == RELEASE:
        return FREE
    if action == RENEW:
        return phase if new_expires > expires else REJECT
    if not digest or not size:
        return REJECT
    if action == BACKUP and phase == CLAIMED:
        return BACKED_UP
    if digest != restored_digest or size != restored_size:
        return REJECT
    if action == VERIFY and phase == BACKED_UP:
        return RESTORED
    if action == PLAN and phase == RESTORED:
        return PLANNED
    if action == APPLY and phase == PLANNED:
        return APPLYING
    return REJECT
