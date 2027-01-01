from transformers import GPT2Config, GPT2LMHeadModel
from calc import compute_params_LLM_Transfomer_Based

model = GPT2LMHeadModel(GPT2Config())   # GPT-2 small shape, random weights, no download

# See every weight of the embeddings, block 0 and the final LayerNorm
for name, p in model.named_parameters():
    if ".h.0." in name or ".h." not in name:
        print(f"{name:40s} {tuple(p.shape)}")

real = sum(p.numel() for p in model.parameters())
mine = compute_params_LLM_Transfomer_Based(L=12, h=768, v=50257)
print(f"PyTorch: {real:,}   formula: {mine:,}   gap: {100 * (real - mine) / real:.2f}%")