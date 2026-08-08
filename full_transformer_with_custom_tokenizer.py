import torch
from custom_tokenizer import tokenize, decode
import torch.nn as nn

EMBEDDING_SIZE = 100
NUM_HEADS = 10
HEAD_SIZE = 10 # recommended to be embedding_size / num_heads

class AttentionHead(nn.Module):
    def __init__(self, embedding_size, head_size):
        super().__init__()
        self.query = nn.Linear(embedding_size, head_size)
        self.key = nn.Linear(embedding_size, head_size)
        self.value = nn.Linear(embedding_size, head_size)
        

class GPT(nn.Module):
    def __init__(self):
        super().__init__()