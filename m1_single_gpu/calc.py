import argparse


def compute_params_LLM_Transfomer_Based(L, h, v):
    """
    L number of transformer layer 
    h hidden dimension 
    v vocabulary size 
    """

    # first you have the token embedding layer:
    s_te = h*v

    # 1 transformer block 
    
    # Layer normalization
    s_ln = 2*2*h #(scale, shift)    
    # Multihead self attention
    s_msa = 4*h**2 + 4*h #(four projections and 4 biases of hidden dim shape)
    # Feed Forward network 
    s_ff = (h*4*h + 4*h) + (4*h*h+h)        # (h--> 4h --> h) 

    s_transformer = L*(s_ln + s_msa + s_ff)

    # Final normalization layer:
    s_fnl = 2*h

    s_params = s_te + s_transformer + s_fnl

    return s_params


def flops_per_token(N, L, h, s):
    """6N (2 forward + 4 backward) + attention matmuls (PaLM appendix)."""
    param_flops = 6 * N 
    attention_extra_flops = 12 * L * h * s #(6* 2*s2*h/s)*L per token 
    return param_flops, attention_extra_flops



GB = 1e9  # decimal gigabytes, like the ZeRO paper

def states_bytes(N, precision='FP32'):
    """Weights + gradients + AdamW m and v = 16 bytes per parameter."""
    if precision == 'FP32':
        weights= 4*N
        grad= 4*N
        extracopy= 0 
        opt = 2*4*N #(momentum and variance) 
    elif precision == 'mixed' : #BF16 + FP32
        weights= 2*N
        grad= 2*N # extra copy in FP32 
        extracopy= 4*N 
        opt = 2*4*N #(momentum and variance needs to be in Full FP32)     
    
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    return weights + grad + extracopy + opt 


# now you need to add memory for activations
def act_bytes(L, s, b, h, a):
    """Korthikanti et al. (2022), 16-bit, no recomputation, per layer x L."""
    per_layer = s * b * h * (34 + 5 * a * s / h)
    return L * per_layer

def act_bytes_full_recompute(L, s, b, h): # full recompute technique 
    """Full recomputation: only each block's input is kept, 2 bytes per value."""
    return L * 2 * s * b * h


def row(name, L, h, v, a, b, s, N_override=None):

    N = compute_params_LLM_Transfomer_Based(L, h, v)

    N_mem = N_override if N_override is not None else N

    dense, attn = flops_per_token(N, L, h, s)

    st = states_bytes(N_mem, precision="FP32")

    act = act_bytes(L, s, b, h, a)

    act_rc = act_bytes_full_recompute(L, s, b, h)

    return [
        name,
        f"{N / 1e6:,.1f}M",
        f"{(dense + attn) / 1e9:,.3f}",
        f"{100 * attn / dense:.1f}%",
        f"{st / 1e9:,.2f}",
        f"{act / 1e9:,.2f}",
        f"{act_rc / 1e9:,.2f}",
        f"{(st + act) / 1e9:,.2f}",
        f"{(st + act_rc) / 1e9:,.2f}"
    ]


def compare_models(b, s, grad_acc):

    header = [
        "Model",
        "Params",
        "GFLOPs/token",
        "Attn/6N",
        "States GB",
        "Act GB",
        "Act RC GB",
        "Total GB",
        "Total RC GB"
    ]

    rows = [
        row(
            "GPT-2 Small",
            L=12, h=768, v=50257,
            a=12, b=b, s=s
        ),
        row(
            "7B (Llama-2 shape)",
            L=32, h=4096, v=32000,
            a=32, b=b, s=s,
            N_override=7e9
        )
    ]

    widths = [
        max(len(str(r[i])) for r in [header] + rows)
        for i in range(len(header))
    ]

    print("\n" + "=" * 80)
    print("MODEL COMPARISON")
    print("=" * 80)

    for r in [header] + rows:
        print("  ".join(
            str(c).rjust(w) for c, w in zip(r, widths)
        ))

    print(f"\nMicro-batch size: {b}")
    print(f"Sequence length: {s}")
    print(f"Gradient accumulation: {grad_acc}")
    print(f"Global batch size: {b * grad_acc}")
    print("RC = Full activation recomputation")
    print("7B model states use nominal 7B parameters.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=12)
    parser.add_argument("--h", type=int, default=768)
    parser.add_argument("--v", type=int, default=50257)
    parser.add_argument("--s", type=int, default=1024)
    parser.add_argument("--b", type=int, default=4)
    parser.add_argument("--a", type=int, default=12)
    parser.add_argument("--grad_acc", type=int, default=8)
    parser.add_argument("--compare", action="store_true")

    args = parser.parse_args()
    L, h, v, s, b, a, grad_acc = args.L, args.h, args.v, args.s, args.b, args.a, args.grad_acc

    params = compute_params_LLM_Transfomer_Based(L, h, v) 
    param_flops, attention_extra_flops = flops_per_token(params, L, h, s)



    print(f'For a model with {L} layers, hidden dim of {h} and a vocabulary size of {v}:')
    print(f'The model have {params / 1e6}M params')


    print(f"param_flops FLOPs/token: {param_flops / 1e6:.2f} M")
    print(f"attention_extra_flops FLOPs/token: {attention_extra_flops / 1e6:.2f} M")
    print(f"Total FLOPs/token: {(param_flops + attention_extra_flops) / 1e9:.3f} G")
    
    model_state_memory = states_bytes(params, precision='FP32')
    print(f"The needed memory for the model state: {(model_state_memory) / 1e9:.3f} G")

   # Activation memory without recomputation
    activation_memory = act_bytes(L, s, b, h, a)

    # Activation memory with full recomputation
    activation_memory_recompute = act_bytes_full_recompute(L, s, b, h)

    print(f"\nMicro-batch size: {b}")
    print(f"Gradient accumulation steps: {grad_acc}")
    print(f"Global batch size: {b * grad_acc}")

    print(f"\nActivation memory: {activation_memory / 1e9:.3f} GB")
    print(f"Activation memory with full recomputation: "
          f"{activation_memory_recompute / 1e9:.3f} GB")

    # Total training memory
    total_memory = model_state_memory + activation_memory
    total_memory_recompute = model_state_memory + activation_memory_recompute

    print(f"\nTotal memory without recomputation: "
          f"{total_memory / 1e9:.3f} GB")

    print(f"Total memory with full recomputation: "
          f"{total_memory_recompute / 1e9:.3f} GB")

    # Activation memory savings
    savings = 1 - activation_memory_recompute / activation_memory

    print(f"Activation memory reduction: {savings * 100:.2f}%")

    if args.compare:
        compare_models(b, s, grad_acc)
