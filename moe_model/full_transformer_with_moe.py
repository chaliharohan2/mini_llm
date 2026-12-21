import sys
from pathlib import Path
import random
import torch
import torch.nn as nn
import tiktoken
import math

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data_pipeline.data import get_batch, iterate_batches
from config import project_path, load_env_file, env_int, env_float, env_bool, env_str

_cfg = load_env_file(Path(__file__).with_suffix(".env"))


DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

MAX_LENGTH = env_int(_cfg, "MAX_LENGTH")
# BATCH_SIZE = env_int(_cfg, "BATCH_SIZE")
EMBEDDING_SIZE = env_int(_cfg, "EMBEDDING_SIZE")
HEAD_SIZE = env_int(_cfg, "HEAD_SIZE")

NUM_HEADS = env_int(_cfg, "NUM_HEADS")
NUM_DECODER_BLOCKS = env_int(_cfg, "NUM_DECODER_BLOCKS")
DROPOUT_VAL = env_float(_cfg, "DROPOUT_VAL")
# LOAD_FROM_PREVIOUS_STATE = env_bool(_cfg, "LOAD_FROM_PREVIOUS_STATE")
NUM_EXPERTS = env_int(_cfg, "NUM_EXPERTS")
MAX_STEPS = env_int(_cfg, "MAX_STEPS")
BATCH_SIZE = env_int(_cfg, "BATCH_SIZE")
MAX_LR = env_float(_cfg, "MAX_LR")
MIN_LR_RATIO = env_float(_cfg, "MIN_LR_RATIO")
WARMUP_STEPS = env_int(_cfg, "WARMUP_STEPS")
TRAIN_FROM_CHECKPOINT = env_bool(_cfg, "TRAIN_FROM_CHECKPOINT")
RESTORE_OPTIM_AND_SCHEDULER = env_bool(_cfg, "RESTORE_OPTIM_AND_SCHEDULER")
MODEL_CHECKPOINT_FILE = env_str(_cfg, "MODEL_CHECKPOINT_FILE")

# initialize tokenizer
tokenizer = tiktoken.get_encoding("o200k_base")
VOCAB_SIZE = tokenizer.n_vocab

"""
Schedule the learning rate: rise linearly from 0 to the max over the first
`WARMUP_STEPS`, then follow half a cosine down to a floor (e.g. 10% of max) by `MAX_STEPS`.
Warmup avoids large steps while Adam's running averages are still poor estimates and the weights
are random; the slow decay at the end lets the loss settle. AdamW multiplies its weight decay by
the current lr, so the decay follows the schedule automatically.
"""
def lr_multiplier(step):
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, MAX_STEPS - WARMUP_STEPS)
    return MIN_LR_RATIO + (1 - MIN_LR_RATIO) * 0.5 * (1 + math.cos(math.pi * progress))

class AttentionHead(nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.head_size = head_size
        self.w_q = nn.Linear(embedding_size, head_size, device=DEVICE)
        self.w_k = nn.Linear(embedding_size, head_size, device=DEVICE)
        self.w_v = nn.Linear(embedding_size, head_size, device=DEVICE)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=DROPOUT_VAL)

    def forward(self, x):

        # this is after x has gotten text and position embedding and gone through layer norm
        B, C, E = x.shape # Batch, context length, embedding size

        q = self.w_q(x)
        k = self.w_k(x)
        v = self.w_v(x)

        query_key_result = (q @ k.transpose(1, 2))/(self.head_size ** 0.5) # (B, C, head_size) x (B, head_size, C) = (batch, C, C)
        query_key_result = query_key_result.masked_fill(torch.tril(torch.ones(C, C, device=DEVICE)) == 0, float('-inf'))
        query_key_result = self.softmax(query_key_result)
        query_key_result = self.dropout(query_key_result)
        attn_out = query_key_result @ v # (B, C, C) * (B, C, head_size) = (B, C, head_size)

        return attn_out

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, embedding_size, head_size):
        super().__init__()
        self.attn_heads = nn.ModuleList(
            [
                AttentionHead(embedding_size=embedding_size, head_size=head_size)
                for _ in range(num_heads)
            ]
        )
        self.proj = nn.Linear(head_size*num_heads, embedding_size, device=DEVICE)
        self.dropout = nn.Dropout(p=DROPOUT_VAL)

    def forward(self, x):
        # after text and position embeddings and layer norm are done
        x = torch.cat([head(x) for head in self.attn_heads], dim=-1) # (B, C, head_size*num_heads)
        x = self.dropout(self.proj(x)) # (B, C, head_size*num_heads) x (head_size*num_heads, E) = (B, C, E)

        return x

class MixtureOfExperts(nn.Module):
    def __init__(self, embedding_size, num_experts):
        super().__init__()


        self.all_experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(embedding_size, 4*embedding_size, device=DEVICE), # B, C, 4*E,
                    nn.ReLU(),
                    nn.Linear(4*embedding_size, embedding_size, device=DEVICE) # B, C, E
                )
                for _ in range(num_experts)
            ]
        )
        self.router = nn.Linear(embedding_size, num_experts, device=DEVICE)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=DROPOUT_VAL) # not used yet

    def forward(self, x):

        B, C, E = x.shape

        # let router choose experts
        router_scores = self.softmax(self.router(x)) # B, C, E -> B, C, num_experts
        top_score, top_indx = torch.max(router_scores, dim=-1) # B, C for top score and indx
        self.last_expert_indx = top_indx.detach() # variable to keep track of experts selected 

        flat_x = x.reshape(-1, E) # B*C, E flatten input since order does not matter, each token processes its own expert
        flat_top_score = top_score.reshape(-1, 1) # B*C, 1
        flat_top_indx = top_indx.reshape(-1) # B*C
        output = torch.zeros_like(flat_x)

        for expert_indx, expert in enumerate(self.all_experts):
            mask = flat_top_indx == expert_indx # only those rows which are activated by the expert will be true
            # only process the rows with those experts
            output[mask] = (expert(flat_x[mask]) * flat_top_score[mask]).to(output.dtype) # casting flat matrices to output in case of dtype mismatch as forward pass is in bf 16
                                                                                            # but model weights are fp32

        return output.view_as(x)

class TransformerDecoderBlock(nn.Module):
    def __init__(self, embedding_size, num_heads, head_size, num_experts):
        super().__init__()
        self.attn_block = MultiHeadAttention(num_heads=num_heads, embedding_size=embedding_size, head_size=head_size)
        self.moe_block = MixtureOfExperts(embedding_size=embedding_size, num_experts=num_experts)
        self.layer_norm_1 = nn.LayerNorm(embedding_size, device=DEVICE)
        self.layer_norm_2 = nn.LayerNorm(embedding_size, device=DEVICE)

    def forward(self, x):

        # after text and positional encoding
        x = x + self.attn_block(self.layer_norm_1(x)) # adding x back for residual connection (B, C, E)
        x = x + self.moe_block(self.layer_norm_2(x)) # adding x back for residual connection (B, C, E)

        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, max_context_length, embedding_size, num_heads, head_size, num_decoder_layers, num_experts):
        super().__init__()
        self.text_embedding_table = nn.Embedding(vocab_size, embedding_size, device=DEVICE)
        self.position_embedding_table = nn.Embedding(max_context_length, embedding_size, device=DEVICE)
        self.transformer = nn.ModuleList(
            [
                TransformerDecoderBlock(embedding_size=embedding_size, num_heads=num_heads, head_size=head_size, num_experts=num_experts)
                for _ in range(num_decoder_layers)
            ]
        )
        self.final_layer_norm = nn.LayerNorm(embedding_size, device=DEVICE)
        self.linear_output = nn.Linear(embedding_size, vocab_size, device=DEVICE)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        # gets the embeddings for the textual content in each batch
        text_embeddings = self.text_embedding_table(x) # B, C -> B, C, E
        # gets the embeddings for the positions of each element of each batch
        input_positions = torch.stack([torch.arange(len(item), device=DEVICE) for item in x])
        position_embeddings = self.position_embedding_table(input_positions) # B, C -> B, C, E

        x = text_embeddings + position_embeddings # B, C, E

        for decoder_block in self.transformer:
            x = decoder_block(x)

        x = self.linear_output(self.final_layer_norm(x)) # (B, C, E) x (E, vocab_size) = (B, C, vocab_size)

        return x

    @torch.no_grad()
    def generate(self, text_input, max_tokens, max_content_length, tokenizer: tiktoken.Encoding, greedy=False):

        tok_input = tokenizer.encode(text_input)
        sequence = torch.tensor(tok_input, device=DEVICE).unsqueeze(0)

        for _ in range(max_tokens):
            preds = self(sequence[:, -max_content_length:]) # Only those previous tokens will go which are within max context length, now [1, C]
            preds = preds[:, -1, :] # take token distribution for last generated token - 1, 1, vocab_size
            preds = self.softmax(preds) 

            if greedy:
                pred_token = torch.argmax(preds, dim=-1) # 1, 1, 1
            else:
                pred_token = torch.multinomial(preds, num_samples=1).squeeze(0)

            print(tokenizer.decode(pred_token.tolist()), end="", flush=True)

            sequence = torch.cat([sequence, pred_token.unsqueeze(0)], dim=-1)


model = GPT(vocab_size=VOCAB_SIZE, max_context_length=MAX_LENGTH, embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS, head_size=HEAD_SIZE, num_decoder_layers=NUM_DECODER_BLOCKS, num_experts=NUM_EXPERTS)
loss_fn = nn.CrossEntropyLoss()
optim = torch.optim.AdamW(params=model.parameters(), lr=MAX_LR)
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer=optim, lr_lambda=lr_multiplier) # for lr decay

start_step = 0
best_val_loss = float('inf')

if TRAIN_FROM_CHECKPOINT: # resume training from a checkpoint
    checkpoint = torch.load(project_path("moe_model", "models", MODEL_CHECKPOINT_FILE), map_location="cpu")
    is_full_checkpoint = "optim" in checkpoint # older checkpoints only contain the model weights
    model.load_state_dict(checkpoint["model"] if is_full_checkpoint else checkpoint)

    if RESTORE_OPTIM_AND_SCHEDULER: # continue the same run from where it stopped
        if not is_full_checkpoint:
            raise ValueError(f"{MODEL_CHECKPOINT_FILE} only has model weights, set RESTORE_OPTIM_AND_SCHEDULER=false to train from it")
        optim.load_state_dict(checkpoint["optim"]) # also restores the current lr
        scheduler.load_state_dict(checkpoint["scheduler"])
        start_step = checkpoint["step"] + 1 # the saved step was already completed
        best_val_loss = checkpoint["best_val_loss"]

    del checkpoint # free this memory, everything needed has been copied out

## To check total parameter count
# total_params = sum(p.numel() for p in model.parameters())
# print("Total params: ", total_params)
# print("In Million params: ", total_params / 1e6)

num_tries = 0
train_loss_vals = []
val_step_interval = 500
val_loss_vals = []
max_checkpoints_to_keep = 3

def remove_old_checkpoints(keep):
    """Delete all but the `keep` most recently saved checkpoints.

    Sorted by save time and not by the step in the filename, since steps start from 0 again when only the model weights are loaded.
    Only files named full_transformer_with_moe_chkpoint_*.pt are touched.
    """
    checkpoints = sorted(
        project_path("moe_model", "models").glob("full_transformer_with_moe_chkpoint_*.pt"),
        key=lambda path: path.stat().st_mtime,
    )
    for old_checkpoint in checkpoints[:-keep]:
        old_checkpoint.unlink()

for step in range(start_step, MAX_STEPS):

    model.train()

    data_in, data_out = get_batch("train", BATCH_SIZE, MAX_LENGTH, device=DEVICE)

    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16): # autocast the forward pass in bf16 to speed up training
        preds = model(data_in)
        B, C, E = preds.shape
        loss = loss_fn(preds.view(B*C, E), data_out.view(B*C))

    train_loss_vals.append(loss.item())

    optim.zero_grad()
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0) # clipping gradients so no massive spikes break the flow
    optim.step()
    scheduler.step()

    del preds, loss # free this memory held by logits

    if step % val_step_interval == 0: # print avg loss every n steps and do validation

        expert_counts = torch.zeros(NUM_DECODER_BLOCKS, NUM_EXPERTS, device=DEVICE)
        model.eval()
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for test_in, test_out in iterate_batches("val", BATCH_SIZE, MAX_LENGTH, shuffle=False, max_batches=100, device=DEVICE):
                val_preds = model(test_in)
                
                # way to check expert collapse suggested by claude
                # Gives number of counts for each expert indx, min length is number of experts so that 0 counts are shown for experts which are not selected
                for layer_num, block in enumerate(model.transformer):
                    expert_counts[layer_num] += torch.bincount(block.moe_block.last_expert_indx.flatten(), minlength=NUM_EXPERTS)

                B, C, E = val_preds.shape
            
                val_loss = loss_fn(val_preds.view(B*C, E), test_out.view(B*C))
                val_loss_vals.append(val_loss.item())

        del val_preds, val_loss # free memory 

        shares = expert_counts / expert_counts.sum(dim=1, keepdim=True)     #  see shares of each expert       
        entropy = -(shares * torch.log(shares.clamp_min(1e-12))).sum(dim=1)        # clamp min to avoid log(0)
        for layer in range(NUM_DECODER_BLOCKS):
            print(f"layer {layer:2d}: max share {shares[layer].max().item():.2f}, "
                f"entropy {entropy[layer].item():.2f} / {torch.log(torch.tensor(NUM_EXPERTS)).item():.2f}")

        avg_train_loss = (sum(train_loss_vals) / float(len(train_loss_vals)))
        avg_val_loss = (sum(val_loss_vals) / float(len(val_loss_vals)))
        print("\nNum Steps: ", step)
        print("\nLatest learning Rate: ", scheduler.get_last_lr()[0])
        print("\nAverage training loss = ", avg_train_loss)
        print("\nAverage val loss = ", avg_val_loss)
        train_loss_vals = []
        val_loss_vals = []

        # Print pytorch memory to track how much is being used
        print(
            f"allocated mem: {torch.cuda.memory_allocated()/1e9:.2f} GB | "
            f"reserved mem: {torch.cuda.memory_reserved()/1e9:.2f} GB | "
            f"max mem allocated: {torch.cuda.max_memory_allocated()/1e9:.2f} GB"
        )

        print("Trying a generation: ")
        model.generate(text_input="The Apollo missions were one of the greatest", max_tokens=50, max_content_length=MAX_LENGTH, tokenizer=tokenizer)
        print("\n")

        # not much risk of overfitting as 10_000 steps is a small portion of the data
        if avg_val_loss < best_val_loss:
            print("\nSaving new model....")
            best_val_loss = avg_val_loss
            torch.save(obj={
                "model": model.state_dict(),
                "optim": optim.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "best_val_loss": best_val_loss
            }, f=project_path("moe_model", "models", f"full_transformer_with_moe_chkpoint_{step}.pt"))
            remove_old_checkpoints(max_checkpoints_to_keep) # only runs after the new model is saved
        # elif num_tries > 0:
        #     print(f"Val loss increased for {num_tries*val_step_interval} steps, abandoning....")
        #     break
        # else:
        #     print(f"Val loss increased for {num_tries*val_step_interval} steps.")
        #     num_tries += 1


