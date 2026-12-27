from contextlib import contextmanager
from typing import Any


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

    def _lock_targets(self, recursive):
        pending = [self]
        seen = set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            if isinstance(value, LockableDict):
                seen.add(id(value))
                yield value
                if recursive:
                    pending.extend(value.values())
            elif isinstance(value, (list, tuple, set)):
                seen.add(id(value))
                pending.extend(value)

    def lock(self, recursive: bool = True) -> None:
        for target in self._lock_targets(recursive):
            target._locked = True

    def unlock(self, recursive: bool = True) -> None:
        for target in self._lock_targets(recursive):
            target._locked = False

    @contextmanager
    def temporarily_unlocked(self, recursive: bool = True):
        recursive = recursive and self._locked
        # A shallow copy may share children even after a key is replaced.
        states = [(target, target._locked) for target in self._lock_targets(recursive)]
        for target, _ in states:
            target._locked = False
        try:
            yield self
        finally:
            if recursive:
                # Include children added during the context before restoring shared nodes.
                self.lock()
            for target, locked in states:
                target._locked = locked

    def copy(self) -> "LockableDict":
        new = LockableDict(auto_wrap=self._auto_wrap)
        dict.update(new, self)
        new._locked = self._locked
        return new

    def __setitem__(self, key, value) -> None:
        self._ensure_unlocked()
        dict.__setitem__(self, key, self._wrap(value))

    def __delitem__(self, key) -> None:
        self._ensure_unlocked()
        dict.__delitem__(self, key)

    def clear(self) -> None:
        self._ensure_unlocked()
        dict.clear(self)

    def pop(self, k, d: Any = ...):
        self._ensure_unlocked()
        if d is ...:
            return dict.pop(self, k)
        return dict.pop(self, k, d)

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
            return LockableDict(value, auto_wrap=True)
        if isinstance(value, list):
            return [self._wrap(v) for v in value]
        if isinstance(value, tuple):
            return tuple(self._wrap(v) for v in value)
        if isinstance(value, set):
            return {self._wrap(v) for v in value}
        return value
