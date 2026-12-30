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







## Data parallelism (DDP)
- When to use:
- What it costs:
- How it fails:
- Numbers I measured: