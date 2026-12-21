# Suggested improvements

| Improvement | Status |
|---|---|
| Learning-rate warmup + cosine decay | Done |
| Resumable checkpoints | Done |
| Tied embeddings | To do, after the 120k-step run |
| Smaller vocab | To do, after the 120k-step run |

## Learning-rate warmup + cosine decay (done)

Schedule the learning rate (not weight decay): rise linearly from 0 to the max over the first
`WARMUP_STEPS`, then follow half a cosine down to a floor (e.g. 10% of max) by `MAX_STEPS`.
Warmup avoids large steps while Adam's running averages are still poor estimates and the weights
are random; the slow decay at the end lets the loss settle. AdamW multiplies its weight decay by
the current lr, so the decay follows the schedule automatically.

```python
import math

MAX_LR = 3e-4
MIN_LR_RATIO = 0.1
WARMUP_STEPS = 500

def lr_multiplier(step):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * progress))

optim = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=0.1)
scheduler = torch.optim.lr_scheduler.LambdaLR(optim, lr_multiplier)

# in the loop, after optim.step():
scheduler.step()
# log scheduler.get_last_lr()[0] alongside the loss
```

## Resumable checkpoints (done)

Only the 3 most recently saved checkpoints are kept.

Save everything needed to continue an interrupted run, not just the weights:

```python
torch.save({
    "model": model.state_dict(),
    "optim": optim.state_dict(),
    "scheduler": scheduler.state_dict(),
    "step": step,
    "best_val_loss": best_val_loss,
}, project_path("moe_model", "full_transformer_with_moe.pt"))

# resume
ckpt = torch.load(path, map_location=DEVICE)
model.load_state_dict(ckpt["model"])
optim.load_state_dict(ckpt["optim"])
scheduler.load_state_dict(ckpt["scheduler"])
start_step = ckpt["step"] + 1
best_val_loss = ckpt["best_val_loss"]
```

The optimizer state is about twice the model size (AdamW keeps two moment estimates per parameter).

## Tied embeddings (to do)

The input embedding (token id -> vector) and the output layer (vector -> score for every token) are
both `vocab_size x embedding_size` tables that store what each token means. Tying makes them share one
matrix, as GPT-2 does. With the current 200,019 vocab this removes 102M of the 760M parameters.

At the end of `GPT.__init__`:

```python
nn.init.normal_(self.text_embedding_table.weight, std=0.02)
nn.init.normal_(self.position_embedding_table.weight, std=0.02)
self.linear_output.weight = self.text_embedding_table.weight
```

The smaller init is needed: `nn.Embedding` defaults to std 1, which makes the starting logits (and
loss) far too large once the same matrix is used as the output layer.

## Smaller vocab (to do)

`o200k_base` has 200,019 tokens, so the two embedding tables hold about 205M of the 256M parameters
that are active per token. A smaller vocab means choosing a different encoding; the current one can't
be cut down. Measured on 7,500 documents from the dataset:

| Encoding | Vocab | Chars/token (all) | Chars/token (Python) | Active params if tied |
|---|---:|---:|---:|---:|
| `o200k_base` (current) | 200,019 | 4.87 | 3.76 | ~153M |
| `cl100k_base` (suggested) | 100,277 | 4.81 | 3.73 | ~102M |
| `gpt2` | 50,257 | 4.37 | 2.15 | ~77M |

`cl100k_base` halves the vocab for about 1% more tokens. `gpt2` is smaller, but needs about 75% more
tokens for Python.

To switch:

1. Change the encoding in `data_pipeline/tokenize_data.py`, `data_pipeline/data.py` and
   `moe_model/full_transformer_with_moe.py`.
2. Re-run `python -m data_pipeline.tokenize_data`. This overwrites the current token files (~31 GB).
3. Copy the new token files to the training server.

Both changes mean training from scratch, since existing checkpoints won't fit, so do them together.
Losses are not directly comparable between encodings. Compare loss divided by chars/token instead.
