# Decisions log

## preamble 
To train on N Gpus , my python script will run N times at once:
- N separate copies one per GPU : each runing copy is a "process". 
- When they start none of the copies know anything about the others. 
- dists.py connect the N copies and hello checks that the connections work.
# dist.py 
- setup() each copy connects to the others and waits for them 
- rank() lets each copy know which one it is, so each can take a different share of the work 
- world() The total number of copies
- print0() every message will be printed N times so this allows to print one process
- cleanup() Disconnect cleanly 



## Training on one GPU
- For LLM a sweet spot in term of batch is between 4M to 60M tokens. This can lead to out of memory issues, since you need memory for: 
- Model weights : N umber of params 
- Model gradients: n_bytes * N
- Optimizer states: 2*n_bytes * N (depends on the used optimizer momontum and variance) 
- Activations are needed to compute the gardients, and they are the one that scales (get larger the most). 

First technique: Activation recomputation:

Save activation partially and recompute them during the backward from the last checkpointed activation. Two strategies:
- Full: Save the activation of each transformer layer.
- Selective:  study which activations grow the largest and have the cheapest recomputation cost in terms of floating-point operations per second (FLOPS).


Second technique: Gradient accumulation 
- split batches into micro batches. 
- perform forward and backward. on each microbatch.  
- sum the gradient of all microbatches. 
- perform optimization. 

gbs = mbs*grad_acc

This allows to reduce activation memory since it grows linearly with batch size by processing smaller micro_batches sequentially. 
Drawback: multiple consecutive forward backward passes per optimization step --> compute overhead and slowing training. 









## Data parallelism (DDP)
- When to use:
- What it costs:
- How it fails:
- Numbers I measured: