import os
import torch
import torch.distributed as dist


def setup():  # no CUDA on Mac (simulate distributed training on CPU)
    backend = "nccl" if torch.cuda.is_available() else "gloo"

    dist.init_process_group(backend)  # connect processes

    if backend == "nccl":
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))  # assign each process to a GPU
    else:
        torch.set_num_threads(1)  # limit each process to one CPU computation thread

    return backend


def rank(): # get rank of current process 
    return dist.get_rank()


def world(): # get the number of processes contributing in the 
    return dist.get_world_size()


def print0(*args): # print only for rank 0
    if rank() == 0:
        print(*args, flush=True)


def cleanup(): # distroy all process group 
    dist.destroy_process_group()