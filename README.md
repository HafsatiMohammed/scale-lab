# scale-lab
** No AI is used for this project. The goal is to learn the concepts and therefore FORCE YOURSELF TO NOT USE AGENTs ***
Hands-on exercises for learning how large models are trained on many GPUs at once.

Each idea is done in three passes:


1. **Build it from scratch**, small enough to understand every line.
2. **Check it** against PyTorch's own version, or against the same training run on a single copy.
3. **Break it on purpose** and write down what goes wrong.

The main reading is *The Ultra-Scale Playbook* (Hugging Face). Each module points to the chapter it follows.

Most exercises run on a laptop. A few need one GPU, and a few need a rented machine with 4–8 GPUs.

---

## How a run works

Training on several GPUs means running the **same script several times at once**, one copy per GPU.

- **`torchrun` creates the copies.** It starts the script N times and gives each copy a name tag: its number (`RANK`, from 0 to N−1) and the total number of copies (`WORLD_SIZE`).
- **`common/dist.py` connects them.** Each copy reads its name tag and connects to the others, so they can share numbers.
- **On a laptop, the copies share the CPU** instead of having a GPU each. It's slower, but they behave the same way, which is all you need to learn how it works.

The number of copies is never written in the code. You choose it on the command line, so the same script works with 2, 4 or 8 copies.

---

## Folder layout

```
scale-lab/
├── README.md
├── hello.py                      checks that the copies can connect (task S.1)
│
├── common/                       shared helpers, used by every exercise
│   ├── __init__.py               empty; lets other scripts import from common/
│   └── dist.py                   setup(), rank(), world(), print0(), cleanup()
│
├── m1_single_gpu/                Module 1
├── m2_collectives_ddp/           Module 2
├── m3_zero_fsdp/                 Module 3
├── m4_tensor_context_parallel/   Module 4
├── m5_pipeline_moe/              Module 5
├── m6_torchtitan/                Module 6
├── m7_training_strategy/         Module 7
├── m8_capstone/                  Module 8
├── coding/                       Coding track
│
└── notes/
    └── decisions.md              what I learned, one block per module
```

### What `common/dist.py` provides

| Function | What it does |
|---|---|
| `setup()` | Connects this copy to the others and waits until all of them are there. Uses NCCL on GPUs and gloo on CPU, chosen automatically. |
| `rank()` | This copy's number: 0, 1, 2, … |
| `world()` | The total number of copies. |
| `print0()` | Prints only from copy 0, so each message appears once instead of N times. |
| `cleanup()` | Disconnects cleanly at the end. |

Every multi-copy script starts with `setup()` and ends with `cleanup()`.

---

## Getting started

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch numpy matplotlib pytest

OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 hello.py
```

You should see a final line saying `OK: all 4 processes agree, sum = 6`. Each of the 4 copies held its own number (0, 1, 2 and 3), they added them together, and every copy got 6.

---

## Running an exercise

Always run from the `scale-lab/` folder.

**With several copies:**

```bash
PYTHONPATH=. OMP_NUM_THREADS=1 torchrun --nproc_per_node=4 m2_collectives_ddp/ring_allreduce.py
```

**With one copy:**

```bash
PYTHONPATH=. python m1_single_gpu/calc.py
```

| Part of the command | Why it's there |
|---|---|
| `PYTHONPATH=.` | Lets a script inside a module folder find `common/`. |
| `OMP_NUM_THREADS=1` | One CPU thread per copy, so the copies don't compete for the same cores. |
| `--nproc_per_node=4` | How many copies to start. |

---

## Modules

### Overview

| # | Folder | The question it answers | Runs on |
|---|---|---|---|
| 1 | `m1_single_gpu/` | Where do memory and time go on one GPU? | Laptop, then 1 GPU |
| 2 | `m2_collectives_ddp/` | How do the copies combine their results? | Laptop |
| 3 | `m3_zero_fsdp/` | How do we stop storing the same thing on every GPU? | Laptop, then 1–2 GPUs |
| 4 | `m4_tensor_context_parallel/` | How do we split one layer across GPUs? | Laptop |
| 5 | `m5_pipeline_moe/` | How do we split a model by depth and by expert? | Laptop and paper |
| 6 | `m6_torchtitan/` | How does production code do it, and how do we survive a crash? | 4–8 GPUs |
| 7 | `m7_training_strategy/` | How do we predict results before spending compute? | 1 GPU |
| 8 | `m8_capstone/` | Can I scale a speech model and explain every bottleneck? | 1 GPU, then 4–8 GPUs |
| C | `coding/` | Threads, locks, async code and system design | Laptop |

The modules build on each other, so do them in order. The coding track runs alongside, about 3–4 hours a week.

The file names below are suggestions. What matters is that each task leaves behind the item in the last column.

### Module 1 · Single GPU — `m1_single_gpu/`

| Task | Files | Done when |
|---|---|---|
| 1.1 Count parameters, FLOPs and memory by hand | `calc.py` | The parameter count is within 1% of PyTorch's, and a 7B model comes out at 112 GB before activations. |
| 1.2 Train and profile a small GPT | `gpt.py`, `profile.py`, `trace.json` | I can say what limits a training step and point to it in the trace. |
| 1.3 Add BF16, checkpointing and `torch.compile` one at a time | `tricks.py`, `results.md` | A table of speed, memory and loss for each variant. |

### Module 2 · Collectives and DDP — `m2_collectives_ddp/`

| Task | Files | Done when |
|---|---|---|
| 2.1 Write ring all-reduce | `ring_allreduce.py`, `test_ring.py` | It matches `dist.all_reduce` on five sizes, including one that doesn't divide evenly. |
| 2.2 Time it from 1 KB to 100 MB | `bench_allreduce.py`, `allreduce_plot.png` | The plot shows the message size where cost stops being fixed overhead and starts growing with size. |
| 2.3 Write mini-DDP with bucketing | `mini_ddp.py` | Gradients match training on a single copy, and I can explain the deliberate hang. |

### Module 3 · ZeRO and FSDP2 — `m3_zero_fsdp/`

| Task | Files | Done when |
|---|---|---|
| 3.1 Shard the optimiser states (ZeRO-1) | `zero1.py` | Parameters match DDP after 10 steps, and I have the memory per copy for 1, 2 and 4 copies. |
| 3.2 Run the same model with FSDP2 | `fsdp2.py`, `fsdp_vs_ddp.md` | I can draw when each block's weights are gathered, used and freed. |
| 3.3 Trigger and diagnose an out-of-memory error | `oom.py`, `oom_diagnosis.md` | I can name every band in the memory snapshot. |

### Module 4 · Tensor and context parallelism — `m4_tensor_context_parallel/`

| Task | Files | Done when |
|---|---|---|
| 4.1 Write column and row parallel linear layers | `parallel_linear.py` | Forward and backward both match a normal `nn.Linear`. |
| 4.2 Shard an attention block | `parallel_attention.py` | The output matches the unsplit block. |
| 4.3 Work through ring attention | `ring_attention_sim.py`, `cost_sheet.md` | The simulation matches full attention, with and without the causal mask. |

### Module 5 · Pipeline and mixture of experts — `m5_pipeline_moe/`

| Task | Files | Done when |
|---|---|---|
| 5.1 Build a two-stage pipeline | `pipeline.py` | Gradients match, and the measured idle time is close to the formula. |
| 5.2 Build a toy mixture-of-experts layer | `moe.py`, `expert_load.png` | The split version matches the single-copy one, and the plot shows the imbalance. |
| 5.3 Design a layout for 70B on 256 GPUs | `layout_70b.md` | Every number on the page has a formula behind it. |

### Module 6 · Real framework — `m6_torchtitan/`

TorchTitan is cloned separately, outside this repo. This folder holds only my recipes and notes.

| Task | Files | Done when |
|---|---|---|
| 6.1 Read TorchTitan's trainer and parallelism code | `code_map.md` | Each of my mini versions points to a real TorchTitan file and function. |
| 6.2 Launch on 4–8 GPUs | `my_recipes.py`, `layouts.md` | A table comparing three layouts, with a two-line explanation for each. |
| 6.3 Kill a run and resume it | `resume_test.md`, `resume_curves.png` | The loss curves match after the restart. |

### Module 7 · Training strategy — `m7_training_strategy/`

| Task | Files | Done when |
|---|---|---|
| 7.1 Run a small scaling-law sweep | `scaling_sweep.py`, `scaling_fit.png` | I predicted the largest model's loss before training it, and recorded the error. |
| 7.2 Compare standard parametrisation with μP | `mup_sweep.py`, `mup_plots.png` | I can explain how μP lets me tune once on a small model. |
| 7.3 Cause a divergence on purpose | `divergence.py`, `checklist.md` | Every line of the checklist links to a run I made. |

### Module 8 · Capstone: scale a speech model — `m8_capstone/`

| Task | Files | Done when |
|---|---|---|
| 8.1 Build a sharded, bucketed audio loader | `audio_loader.py` | Padding waste has dropped, and the loader is faster than a training step. |
| 8.2 Train on 1, 2, 4 and 8 GPUs | `train.py`, `scaling.md`, `scaling_plot.png` | A scaling plot, one fix with before-and-after numbers, and a quality comparison. |
| 8.3 Write it up | `report.md` | Someone else has reproduced one run from the instructions alone. |

### Coding track — `coding/`

| Task | Files | Done when |
|---|---|---|
| C.1 Threads, processes and the GIL | `gil_bench.py` | My timing table matches my explanation. |
| C.2 Bounded producer–consumer queue | `bounded_queue.py`, `test_bounded_queue.py` | The tests pass 1,000 runs in a row. |
| C.3 Async prefetcher with backpressure | `prefetcher.py` | The plot shows how many parallel downloads it takes for the consumer never to wait. |
| C.4 System design on paper | `design_loader.md`, `design_checkpoints.md`, `design_scheduler.md` | Each design fits on one page and names its weakest point. |

---

## Working rules

- **A task is finished when its "done when" check passes**, not when the time runs out.
- **Every script checks itself.** It compares its result with a reference (PyTorch's version, or a run on a single copy) and stops with an error if they differ.
- **Break things on purpose.** Each "Break it" step shows how a technique fails in practice. Write down what happened.
- **After each module, add a block to `notes/decisions.md`:**

  ```markdown
  ## <technique>
  - When to use:
  - What it costs:
  - How it fails:
  - Numbers I measured:
  ```

---

## Progress

- [x] S.1 Set up the lab and run `hello.py`
- [x] 1.1 Count parameters, FLOPs and memory by hand
- [ ] 1.2 Train and profile a small GPT
- [ ] 1.3 Add BF16, checkpointing and `torch.compile`
- [ ] 2.1 Write ring all-reduce
- [ ] 2.2 Time it from 1 KB to 100 MB
- [ ] 2.3 Write mini-DDP with bucketing
- [ ] 3.1 Shard the optimiser states (ZeRO-1)
- [ ] 3.2 Run the same model with FSDP2
- [ ] 3.3 Trigger and diagnose an out-of-memory error
- [ ] 4.1 Write column and row parallel linear layers
- [ ] 4.2 Shard an attention block
- [ ] 4.3 Work through ring attention
- [ ] 5.1 Build a two-stage pipeline
- [ ] 5.2 Build a toy mixture-of-experts layer
- [ ] 5.3 Design a layout for 70B on 256 GPUs
- [ ] 6.1 Read TorchTitan's trainer and parallelism code
- [ ] 6.2 Launch on 4–8 GPUs
- [ ] 6.3 Kill a run and resume it
- [ ] 7.1 Run a small scaling-law sweep
- [ ] 7.2 Compare standard parametrisation with μP
- [ ] 7.3 Cause a divergence on purpose
- [ ] 8.1 Build a sharded, bucketed audio loader
- [ ] 8.2 Train on 1, 2, 4 and 8 GPUs
- [ ] 8.3 Write it up
- [ ] C.1 Threads, processes and the GIL
- [ ] C.2 Bounded producer–consumer queue
- [ ] C.3 Async prefetcher with backpressure
- [ ] C.4 System design on paper

---

## Resources

- **The Ultra-Scale Playbook** (Hugging Face): the main text for modules 1–5.
- **Stanford CS336, Spring 2026**: lectures on GPUs, parallelism and scaling laws; assignments 2 and 3.
- **TorchTitan** (`github.com/pytorch/torchtitan`): production code for module 6.
- **Smol Training Playbook** (Hugging Face): running a training job end to end, for module 7.

The step-by-step instructions for every task are in *Large-scale training study plan.pdf*.

