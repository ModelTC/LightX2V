"""Optional sparse operator plan scoped to the current decoder invocation."""

from contextlib import contextmanager
from contextvars import ContextVar

active_plan = ContextVar("sparse_operator_plan", default=None)


@contextmanager
def sparse_plan(plan):
    token = active_plan.set(plan)
    try:
        yield
    finally:
        active_plan.reset(token)
