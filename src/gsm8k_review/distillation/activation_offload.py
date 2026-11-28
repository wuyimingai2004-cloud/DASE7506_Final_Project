"""Fit the frozen LoRA configuration with large saved activations stored in host RAM."""
import torch
from .train import fit


def pack(tensor):
    if tensor.is_cuda and tensor.grad_fn is not None and tensor.numel()*tensor.element_size() >= 512*1024:
        return tensor.device, tensor.detach().cpu()
    return tensor.detach()


def unpack(saved):
    if isinstance(saved, tuple):
        device, tensor=saved
        return tensor.to(device)
    return saved


if __name__=="__main__":
    with torch.autograd.graph.saved_tensors_hooks(pack,unpack):
        fit("distilled")
