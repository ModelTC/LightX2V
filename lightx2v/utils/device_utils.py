import torch


def get_device_module(device: torch.device | str):
    device = torch.device(device)
    get_module = getattr(torch, "get_device_module", None)
    if get_module is not None:
        return get_module(device)
    return getattr(torch, device.type, None)


def _accelerator_api(device: torch.device):
    accelerator = getattr(torch, "accelerator", None)
    current_accelerator = getattr(accelerator, "current_accelerator", None)
    if current_accelerator is None:
        return None
    current = current_accelerator(check_available=True)
    if current is not None and current.type == device.type:
        return accelerator
    return None


def is_device_available(device: torch.device | str) -> bool:
    module = get_device_module(device)
    is_available = getattr(module, "is_available", None)
    return bool(is_available()) if is_available is not None else False


def synchronize_device(device: torch.device | str) -> None:
    device = torch.device(device)
    accelerator = _accelerator_api(device)
    if accelerator is not None:
        accelerator.synchronize(device)
        return
    module = get_device_module(device)
    synchronize = getattr(module, "synchronize", None)
    if synchronize is not None:
        synchronize(device)


def empty_device_cache(device: torch.device | str) -> None:
    device = torch.device(device)
    accelerator = _accelerator_api(device)
    if accelerator is not None:
        accelerator.empty_cache()
        return
    module = get_device_module(device)
    empty_cache = getattr(module, "empty_cache", None)
    if empty_cache is not None:
        empty_cache()