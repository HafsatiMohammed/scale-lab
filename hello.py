import torch
import torch.distributed as dist
from common.dist import setup, rank, world, print0, cleanup

backend = setup()
device = "cuda" if backend == "nccl" else "cpu"

x = torch.tensor([float(rank())], device=device)
print(f"rank {rank()} of {world()}: before = {x.item()}", flush=True)

dist.all_reduce(x) # sum over all valued of each process 
print(f"rank {rank()}: after = {x.item()}", flush=True)

N = world()
expected = N * (N - 1) / 2
assert x.item() == expected, f"got {x.item()}, expected {expected}"
print0(f"OK: all {N} processes agree, sum = {x.item():.0f}")

cleanup()