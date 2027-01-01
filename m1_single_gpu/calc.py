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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--L", type=int, default=12)
    parser.add_argument("--h", type=int, default=768)
    parser.add_argument("--v", type=int, default=50257)

    args = parser.parse_args()
    L, h, v = args.L, args.h, args.v

    print(f'For a model with {L} layers, hidden dim of {h} and a vocabulary size of {v}:')
    print(f'The model have {compute_params_LLM_Transfomer_Based(L, h, v) / 1e6}M params')


