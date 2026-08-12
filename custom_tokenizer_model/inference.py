import sys
from pathlib import Path
from custom_tokenizer import Custom_Tokenizer
import torch
import torch.nn as nn
import json
from full_transformer_with_custom_tokenizer import MAX_LENGTH, EMBEDDING_SIZE, HEAD_SIZE, NUM_DECODER_BLOCKS, NUM_HEADS, GPT

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import project_path

device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# load tokenizer
tokenizer = Custom_Tokenizer()
merges, vocab, _ = tokenizer.load_trained_tokenizer(mode="inference")
vocab_size = len(vocab)

# load model
model = GPT(vocab_size=vocab_size, max_context_length=MAX_LENGTH, embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS, head_size=HEAD_SIZE, num_decoder_layers=NUM_DECODER_BLOCKS)

model.load_state_dict(torch.load(project_path("custom_tokenizer_model", "full_transformer_custom_tokenizer_tiny_shakespeare.pt")))
model.eval()

print("Generate: ")

# from new line start
# model.generate(500, token_to_char=token_to_char, max_context_length=MAX_LENGTH, start_token=0)

# from sentence start
start_word = "ROMEO:"
print(start_word, end="", flush=True)
start_tokens = tokenizer.tokenize(merges=merges, text=start_word)
model.generate(800, tokenizer=tokenizer, vocab=vocab, max_context_length=MAX_LENGTH, start_token=start_tokens)
print("\n")