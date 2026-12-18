import sys
from pathlib import Path
import random
import torch
import torch.nn as nn
import tiktoken
from data_pipeline.data import get_batch, iterate_batches

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import project_path, load_env_file, env_int, env_float, env_bool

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

# initialize tokenizer
tokenizer = tiktoken.get_encoding("o200k_base")
VOCAB_SIZE = tokenizer.n_vocab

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

        # let router choose experts
        router_scores = self.softmax(self.router(x)) # B, C, E -> B, C, num_experts
        sorted_scores, sorted_indices = torch.sort(router_scores, dim=-1, descending=True)

        output = torch.zeros_like(x) # new tensor so that x is not changed

        for i, batch in enumerate(sorted_scores):
            for j, tok_score in enumerate(batch):
                # choose most likely expert for now, later top-k
                expert_score, expert_indx = tok_score[0], sorted_indices[i][j][0] 
                output[i][j] = self.all_experts[expert_indx](x[i][j]) * expert_score 
                
        return output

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

    def generate(self, tok_input, max_tokens, max_content_length, tokenizer: tiktoken.Encoding, greedy=False):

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


gpt_model = GPT(vocab_size=VOCAB_SIZE, max_context_length=100, embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS, head_size=HEAD_SIZE, num_decoder_layers=NUM_DECODER_BLOCKS, num_experts=NUM_EXPERTS)   

gpt_model.generate([5], 4, 100, tokenizer=tokenizer, greedy=False)
