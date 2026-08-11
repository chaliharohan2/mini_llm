import torch
from custom_tokenizer import create_vocab, decode
import torch.nn as nn
import json
import ast

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

MAX_LENGTH = 300
BATCH_SIZE = 32
EMBEDDING_SIZE = 200
HEAD_SIZE = 20

NUM_HEADS = 10
NUM_DECODER_BLOCKS = 6
DROPOUT_VAL = 0.1
TRAIN_TOKENIZER = True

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

class FeedForward(nn.Module):
    def __init__(self, embedding_size):
        super().__init__()
        self.l1 = nn.Linear(embedding_size, 4*embedding_size, device=DEVICE) # B, C, 4*E
        self.relu = nn.ReLU()
        self.l2 = nn.Linear(4*embedding_size, embedding_size, device=DEVICE) # B, C, E
        self.dropout = nn.Dropout(p=DROPOUT_VAL)

    def forward(self, x):

        # x after passing through attention and going through layer norm
        return self.dropout(self.l2(self.relu(self.l1(x))))

class TransformerDecoderBlock(nn.Module):
    def __init__(self, embedding_size, num_heads, head_size):
        super().__init__()
        self.attn_block = MultiHeadAttention(num_heads=num_heads, embedding_size=embedding_size, head_size=head_size)
        self.feed_forward_block = FeedForward(embedding_size=embedding_size)
        self.layer_norm_1 = nn.LayerNorm(embedding_size, device=DEVICE)
        self.layer_norm_2 = nn.LayerNorm(embedding_size, device=DEVICE)

    def forward(self, x):

        # after text and positional encoding
        x = x + self.attn_block(self.layer_norm_1(x)) # adding x back for residual connection (B, C, E)
        x = x + self.feed_forward_block(self.layer_norm_2(x)) # adding x back for residual connection (B, C, E)

        return x


class GPT(nn.Module):
    def __init__(self, vocab_size, max_context_length, embedding_size, num_heads, head_size, num_decoder_layers):
        super().__init__()
        self.text_embedding_table = nn.Embedding(vocab_size, embedding_size, device=DEVICE)
        self.position_embedding_table = nn.Embedding(max_context_length, embedding_size, device=DEVICE)
        self.transformer = nn.ModuleList(
            [
                TransformerDecoderBlock(embedding_size=embedding_size, num_heads=num_heads, head_size=head_size)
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

    def generate(self, max_tokens, token_to_char, max_context_length, start_token=1, greedy=False):
        with torch.no_grad():
            sequence = torch.tensor([start_token], device=DEVICE).unsqueeze(0) if type(start_token) == int else torch.tensor(start_token, device=DEVICE).unsqueeze(0)
            for _ in range(max_tokens):
                preds = self(sequence[:, -max_context_length:]) # 1, C, vocab_size - making sure only the max context length tokens go in
                preds = preds[:, -1, :] # only interested in the last token vals - 1, vocab_size
                preds = self.softmax(preds) # get probabilities of each word in vocab - 1, vocab_size
                # if greedy decoding then take most likely token only
                if greedy:
                    pred = torch.argmax(preds, dim=-1).unsqueeze(0)
                else:
                    pred = torch.multinomial(preds, num_samples=1)
                pred_token = token_to_char.get(pred.item())
                print(pred_token, end="", flush=True)

                sequence = torch.cat([sequence, pred], dim=1)

# load the dataset
with open("../shakespeare_dataset.txt", mode="r") as f:
    dataset = f.read()

if TRAIN_TOKENIZER:
    merges, vocab = create_vocab(text=dataset)
    # save the merges
    saved_merges = {str(k): v for k, v in merges.items()}
    with open("./merges.json", mode="w") as f:
        json.dump(obj=saved_merges, fp=f, indent=2, ensure_ascii=False)
    # save the vocab
    saved_vocab = {k: str(v) for k, v in vocab.items()}
    with open("./vocab.json", mode="w") as g:
        json.dump(obj=saved_vocab, fp=g, indent=2, ensure_ascii=False)
else:
    # load the merges
    with open("./merges.json", mode="r") as f:
        saved_merges = json.load(fp=f)
    merges = {ast.literal_eval(k): v for k, v in saved_merges.items()}
    # load the vocab
    with open("./vocab.json", mode="r") as g:
        saved_vocab = json.load(fp=g)
    vocab = {int(k): ast.literal_eval(v) for k, v in saved_vocab.items()}

if __name__ == "__main__":
    ...