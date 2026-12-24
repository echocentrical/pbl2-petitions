"""Pick the torch device for a model service: the configured one, or the best one that works here."""
import torch


def pick_device(name: str = "auto") -> torch.device:
    """"auto" tries CUDA, then Apple Metal (mps), then the CPU (which is what an Intel Mac uses)."""
    if name != "auto":
        return torch.device(name)
    for kind, available in (("cuda", torch.cuda.is_available()), ("mps", torch.backends.mps.is_available())):
        if available:
            try:
                torch.zeros(1, device=kind)  # confirm the GPU is actually usable
                return torch.device(kind)
            except RuntimeError:
                pass
    return torch.device("cpu")
