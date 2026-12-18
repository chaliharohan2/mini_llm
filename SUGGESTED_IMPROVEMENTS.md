# Suggested improvements

## Learning-rate warmup + cosine decay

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

## Resumable checkpoints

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
