
import torch 
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch.nn.functional as F

class IntegerSequenceLoopDataset(Dataset):
    # this is a Dataset class that generates token id sequences
    def __init__(self, seq_len, vocab_size, num_samples):
        super().__init__()
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self.num_samples = num_samples

    def __len__(self):
        return self.num_samples


    def __getitem__(self, idx):
        # return a tensor of length T that starts at a random integer between 0 and vocab_size-1 inclusize and wraps around if needed
        import random
        elem = random.randrange(self.vocab_size)
        x = []
        while len(x) < self.seq_len:
            # elements should be between 0...vocab_size-1
            if elem > self.vocab_size - 1:
                elem = 0
            x.append(elem)
            elem += 1

        return torch.tensor(x)



def q_sample(x0, t, mask_id, mask_probs):
    # x0: (B, L)
    # t:  (B,)
    
    B, L = x0.shape
    
    # mask probability per example
    p = mask_probs[t]                  # shape (B,)
    
    # sample mask
    rand = torch.rand(B, L, device=x0.device)
    mask = rand < p[:, None]           # (B, L)
    
    xt = x0.clone()
    xt[mask] = mask_id
    
    return xt, mask


class SelfAttentionHead(nn.Module):
	# this class implements a single head of a self attention block
	def __init__(self, seq_len, d_model, d_k, d_v, p_drop, causal):
		super().__init__()
		self.value_network = nn.Linear(d_model, d_v)
		self.query_network = nn.Linear(d_model, d_k)
		self.key_network = nn.Linear(d_model, d_k)
		self.d_k = d_k
		self.softmax = nn.Softmax(dim=-1)
		self.causal = causal
		self.dropout = nn.Dropout(p_drop)

	def forward(self, x):
		# x has shape (B, T, d_model)
		values = self.value_network(x) # (B, T, d_v)
		queries = self.query_network(x) # (B, T, d_k)
		keys = self.key_network(x) # (B, T, d_k)
		scores = queries @ keys.transpose(-2, -1)/np.sqrt(self.d_k) # (batch, T, T)
		if self.causal:
			T = scores.size(-1)
			mask = torch.triu(torch.ones(T, T, device = scores.device), diagonal = 1).bool()
			scores = scores.masked_fill(mask, float('-inf'))

		attention_weights = self.softmax(scores) # (batch, T, T)
		attention_weights = self.dropout(attention_weights)
		result = attention_weights @ values # (B, T, d_v)
		return result


class SelfAttentionBlock(nn.Module):
	# this class implements self attention
	# input tensor has dimensions: (batch, seq_len, d_model)
	# batch: batch_size 
	# seq_len: a sequence of tokens is fed at the same time to the module, rather than one by one
	# model_dim: the embedding dimensionality that is used to reprent each token
	# the output consists of the same dimensionality as the input: (batch, seq_len, model_dim)
	def __init__(self, n_heads, seq_len, d_model, p_drop, causal):
		super().__init__()
		assert d_model % n_heads == 0, 'model_dim should be a multiple of n_heads'
		d_k = d_model // n_heads
		d_v = d_model // n_heads
		self.heads = [SelfAttentionHead(seq_len, d_model, d_k, d_v, p_drop, causal) for _ in range(n_heads)]
		self.linear = nn.Linear(d_model, d_model)


	def forward(self, x):
		# x has shape (B, T, d_model)
		head_outputs = [head(x) for head in self.heads]
		out = torch.cat(head_outputs, dim = -1)

		return out


class TransformerBlock(nn.Module): 
	# this class implements a transformer, using the selfAttentionBlock
	def __init__(self, n_heads, seq_len, d_model, sa_p_drop, ff_dim, ff_p_drop, causal = False):
		super().__init__()
		self.self_attention = SelfAttentionBlock(n_heads=n_heads, seq_len=seq_len, d_model=d_model, p_drop=sa_p_drop, causal = causal)
		self.layernorm_sa = nn.LayerNorm(d_model)
		self.layernorm_ff = nn.LayerNorm(d_model)

		self.ff = nn.Sequential(
			nn.Linear(d_model, ff_dim),
			nn.GELU(),
			nn.Dropout(p = ff_p_drop),
			nn.Linear(ff_dim, d_model),
			nn.Dropout(p = ff_p_drop),
			)


	def forward(self, x): 
		# x is the input tensor fo shape (B, T, d_model)
		# Stage 1: self attention with pre-LN
		a = self.self_attention(self.layernorm_sa(x)) 
		x = x + a

		# Stage 2: mlp
		f = self.ff(self.layernorm_ff(x))
		x = x + f
		
		return x

class TokenPositionalEmbedding(nn.Module):
    def __init__(self, vocab_size: int, d_model: int, max_len: int, noise_steps:int):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.pos_noise = nn.Embedding(noise_steps+1, d_model)
        self.noise_steps = noise_steps

    def forward(self, token_ids, noise_levels):  # token_ids: (B, T), noise_levels.shape = (B,)
        B, T = token_ids.shape
        positions = torch.arange(T, device=token_ids.device).unsqueeze(0)  # (1, T)
        noise_embed = self.pos_noise(noise_levels).unsqueeze(1)
        x = self.tok(token_ids) + self.pos(positions) +  noise_embed  # (B, T, d_model)
        return x


class TransfomerModel(nn.Module):
    def __init__(self,
        vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_layers: int,
        seq_len: int,
        noise_steps: int,
        emb_p_drop: float = 0.1,
        trx_p_drop: float = 0.1): # used in transformer in the self attention and ff parts
        super().__init__()
        self.embed = TokenPositionalEmbedding(vocab_size = vocab_size, d_model = d_model, max_len = seq_len, noise_steps = noise_steps)
        self.dropout = nn.Dropout(emb_p_drop)
        self.blocks = nn.ModuleList([
            TransformerBlock(n_heads=n_heads, seq_len=seq_len, d_model=d_model, sa_p_drop=trx_p_drop, ff_dim=d_ff, ff_p_drop=trx_p_drop)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size - 1, bias=False) # this converts to vocab_size logits. (B, T, d_model) -> (B, T, vocab_size)

    def forward(self, token_ids, noise_levels):
        # token_ids has shape (B, T) and contains indices from 0...vocab_size-1. 
        x = self.embed(token_ids, noise_levels)
        x = self.dropout(x)
        for blk in self.blocks:
            x = blk(x)                                    # (B, T, d_model)
        x = self.norm(x)
        logits = self.lm_head(x)                          # (B, T, vocab_size)
        return logits




# Generate sequences
def generate(model, seq_len, MASK_ID, alpha_bar, betas, device, T):
    model.eval()
    with torch.no_grad():
        
        x = torch.full((1, seq_len), MASK_ID, dtype=torch.long, device=device)
        for t in range(T-1, -1, -1):
            x0_logits = model(x, torch.tensor([t], dtype=torch.long, device=device)) # shape: 1, seq_len, vocab_size
            # get the x_{t-1} implied by x0. 
            # 1. All unmasked positions in x are kept as-is in x_{t-1}
            # 2. For masked positions in x, we either have a mask in x_{t-1} or we sample from the token distribution on that position in x0
            p_x0 = nn.Softmax(dim=2)(x0_logits)
        
            
            a_t = alpha_bar[t]
            a_prev = torch.tensor(1.0, device=device) if t == 0 else alpha_bar[t - 1]
            b_t = betas[t]
        
            reveal_prob = a_prev * b_t / (1.0 - a_t)
            stay_mask_prob = (1.0 - a_prev) / (1.0 - a_t)
            x_prev = x.clone()
            masked = (x == MASK_ID)
    
            if masked.any():
                token_probs = p_x0[masked] * reveal_prob            # [num_masked, K]
                mask_col = torch.full(
                    (token_probs.shape[0], 1),
                    stay_mask_prob.item(),
                    device=token_probs.device
                )
                probs = torch.cat([token_probs, mask_col], dim=-1)  # [num_masked, K+1]
            
                sampled = torch.multinomial(probs, 1).squeeze(-1)
                x_prev[masked] = sampled
                
            x = x_prev
                    
    return x