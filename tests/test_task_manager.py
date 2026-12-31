from types import SimpleNamespace

from lightx2v.server.task_manager import TaskManager, TaskStatus


def test_cancel_between_selection_and_start():
    manager = TaskManager()
    manager.create_task(SimpleNamespace(task_id="first"))
    manager.create_task(SimpleNamespace(task_id="next"))
    selected = manager.wait_for_next_pending_task()
    assert selected == "first"

    assert manager.cancel_task(selected)
    cancelled = manager.get_task_status(selected)
    assert manager.start_task(selected) is None
    assert manager.get_task_status(selected) == cancelled
    assert manager.get_task(selected).status == TaskStatus.CANCELLED
    assert manager.get_service_status()["failed_tasks"] == 0
    assert manager.get_next_pending_task() == "next"
