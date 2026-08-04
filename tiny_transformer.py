import math
import torch
import torch.nn as nn
import torch.nn.functional as F

print("=== tiny_transformer.py loaded ===")

# -----------------------
# Simple character tokenizer
# -----------------------

class CharTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.vocab_size = len(chars)

    def encode(self, s):
        return [self.stoi[ch] for ch in s]

    def decode(self, ids):
        return "".join(self.itos[i] for i in ids)


# -----------------------
# Multi-Head Self Attention
# -----------------------

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, block_size):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.block_size = block_size

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1)
        att = att.masked_fill(mask == 1, float("-inf"))

        weights = F.softmax(att, dim=-1)
        out = weights @ v

        out = out.transpose(1, 2).contiguous().reshape(B, T, C)
        out = self.proj(out)
        return out


# -----------------------
# Feedforward Network
# -----------------------

class FeedForward(nn.Module):
    def __init__(self, d_model, expansion=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.ReLU(),
            nn.Linear(expansion * d_model, d_model),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------
# Transformer Block
# -----------------------

class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, block_size):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, num_heads, block_size)
        self.ff = FeedForward(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x


# -----------------------
# Full Tiny Transformer Model
# -----------------------

class TinyTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=64, num_heads=4, num_layers=2, block_size=64):
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.pos_embedding = nn.Embedding(block_size, d_model)

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, block_size)
            for _ in range(num_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding(idx)
        positions = torch.arange(T, device=idx.device)
        pos_emb = self.pos_embedding(positions)[None, :, :]
        x = tok_emb + pos_emb

        for block in self.blocks:
            x = block(x)

        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            logits_flat = logits.reshape(B * T, -1)
            targets_flat = targets.reshape(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits_last = logits[:, -1, :]
            probs = F.softmax(logits_last, dim=-1)
            next_id = torch.argmax(probs, dim=-1, keepdim=True)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


# -----------------------
# Helpers: dataset & batching
# -----------------------

def build_dataset(tokenizer, text):
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    return data

def get_batch(data, block_size, batch_size, device):
    # random starting positions
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+1+block_size] for i in ix])
    return x.to(device), y.to(device)


# -----------------------
# Training loop
# -----------------------

if __name__ == "__main__":
    print("=== running training demo ===")

    # Small, fictional educational text for the training demonstration.
    raw_text = """
    the lantern academy is a fictional school beside a quiet harbor.
    students study patterns in stories, numbers, music, and nature.
    each lesson encourages careful questions and thoughtful experiments.
    the library owl reminds everyone that small examples can teach big ideas.
    """

    tokenizer = CharTokenizer(raw_text)
    print("Vocab size:", tokenizer.vocab_size)

    block_size = 64
    batch_size = 16
    d_model = 64
    num_heads = 4
    num_layers = 2

    data = build_dataset(tokenizer, raw_text)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    model = TinyTransformer(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        block_size=block_size,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    max_steps = 500

    for step in range(max_steps + 1):
        model.train()
        x, y = get_batch(data, block_size, batch_size, device)
        logits, loss = model(x, targets=y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 50 == 0:
            print(f"step {step:4d} | loss {loss.item():.4f}")

    # ---- Generate text after training ----
    model.eval()
    start_text = "the lantern "
    start_ids = tokenizer.encode(start_text)
    x = torch.tensor([start_ids], dtype=torch.long).to(device)

    out_ids = model.generate(x, max_new_tokens=120)[0].tolist()
    generated = tokenizer.decode(out_ids)

    print("\n=== Generated text after training ===")
    print(generated)
