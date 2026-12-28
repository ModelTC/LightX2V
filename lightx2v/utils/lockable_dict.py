from contextlib import contextmanager


def _lock_targets(pending, recursive):
    if not recursive:
        yield from pending
        return

    seen = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        if isinstance(value, LockableDict):
            seen.add(id(value))
            yield value
            pending.extend(value.values())
        elif isinstance(value, (list, tuple)):
            seen.add(id(value))
            pending.extend(value)


class LockableDict(dict):
    """Lock dictionary writes, including nested dictionaries inside lists and tuples.

    Containers remain mutable. With auto_wrap enabled, their nested dictionaries
    participate in recursive locking just like direct dictionary values.
    """

    def __init__(self, *args, auto_wrap: bool = True, **kwargs):
        self._locked: bool = False
        self._auto_wrap: bool = auto_wrap
        self.update(*args, **kwargs)

    @property
    def locked(self) -> bool:
        return self._locked

    def lock(self, recursive: bool = True) -> None:
        for target in _lock_targets([self], recursive):
            target._locked = True

    def unlock(self, recursive: bool = True) -> None:
        for target in _lock_targets([self], recursive):
            target._locked = False

    @contextmanager
    def temporarily_unlocked(self, recursive: bool = True):
        recursive = recursive and self._locked
        locked = []
        unlocked = []
        for target in _lock_targets([self], recursive):
            if target._locked:
                locked.append(target)
                target._locked = False
            else:
                unlocked.append(target)
        try:
            yield self
        finally:
            # Replaced children can still be shared by a shallow copy and have new descendants.
            for target in _lock_targets(locked, recursive):
                target._locked = True
            for target in unlocked:
                target._locked = False

    def copy(self) -> "LockableDict":
        new = LockableDict(auto_wrap=self._auto_wrap)
        dict.update(new, self)
        new._locked = self._locked
        return new

    __copy__ = copy

    def __setitem__(self, key, value) -> None:
        self._ensure_unlocked()
        dict.__setitem__(self, key, self._wrap(value))

    def __delitem__(self, key) -> None:
        self._ensure_unlocked()
        dict.__delitem__(self, key)

    def clear(self) -> None:
        self._ensure_unlocked()
        dict.clear(self)

    def pop(self, *args):
        self._ensure_unlocked()
        return dict.pop(self, *args)

    def popitem(self):
        self._ensure_unlocked()
        return dict.popitem(self)

    def setdefault(self, key, default=None):
        # If key doesn't exist, setdefault will write, need to check lock
        if key not in self:
            self._ensure_unlocked()
            default = self._wrap(default)
        return dict.setdefault(self, key, default)

    def update(self, *args, **kwargs) -> None:
        self._ensure_unlocked()
        for key, value in dict(*args, **kwargs).items():
            dict.__setitem__(self, key, self._wrap(value))

    # Python 3.9 in-place union: d |= x
    def __ior__(self, other):
        self.update(other)
        return self

    def __getattr__(self, key: str):
        """Allow attribute-style access: d.key instead of d['key']"""
        try:
            return self[key]
        except KeyError:
            raise AttributeError(f"'LockableDict' object has no attribute '{key}'")

    def _ensure_unlocked(self) -> None:
        if self._locked:
            raise TypeError("Dictionary is locked, current operation not allowed.")

    def _wrap(self, value):
        if not self._auto_wrap or isinstance(value, LockableDict):
            return value
        if isinstance(value, dict):
            return LockableDict(value)
        if isinstance(value, list):
            return [self._wrap(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self._wrap(v) for v in value)
        if isinstance(value, set):
            # Set elements must be hashable, so they cannot contain a LockableDict.
            return set(value)
        return value
