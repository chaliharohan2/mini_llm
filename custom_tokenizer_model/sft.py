import sys
from pathlib import Path
from custom_tokenizer import Custom_Tokenizer_SFT
import torch
import torch.nn as nn
from full_transformer_with_custom_tokenizer import MAX_LENGTH, EMBEDDING_SIZE, HEAD_SIZE, NUM_DECODER_BLOCKS, NUM_HEADS, GPT
import json
import random

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import project_path, load_env_file, env_int

_cfg = load_env_file(Path(__file__).with_suffix(".env"))

BATCH_SIZE = env_int(_cfg, "BATCH_SIZE")
DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

# Update the tokenizer with chat-control and unknown-character tokens.
new_tokens = ["<user>", "<assistant>", "<end>", "<unk>", "<pad>"]
tokenizer = Custom_Tokenizer_SFT()
merges, vocab, old_vocab_size = tokenizer.load_trained_tokenizer(mode="test", new_tokens=new_tokens)
new_vocab_size = len(vocab)

def update_embeddings(old_text_embeddings: nn.Embedding, new_vocab_size: int):
    new_text_embeddings = nn.Embedding(new_vocab_size, EMBEDDING_SIZE, device=DEVICE)
    with torch.no_grad():
        new_text_embeddings.weight[:old_text_embeddings.weight.size(0), :] = old_text_embeddings.weight
    return new_text_embeddings

def update_final_proj_layer(old_linear_proj: nn.Linear, new_vocab_size: int):
    new_linear_output = nn.Linear(EMBEDDING_SIZE, new_vocab_size, device=DEVICE)

    with torch.no_grad():
        # linear layers in pytorch store their weights transposes i.e. nn.Linear(2,3) has shape 3,2
        # That is why, since vocab size is column length (out_features), it is actually stored as the rows in memory so we update the rows instead
        new_linear_output.weight[:old_linear_proj.weight.size(0), :] = old_linear_proj.weight
        new_linear_output.bias[:old_linear_proj.bias.size(0)] = old_linear_proj.bias

    return new_linear_output

def dataset_formatter_helper(input_text: str, output_text: str, tokenizer: Custom_Tokenizer_SFT, merges: dict, vocab: dict):
    input_seq = tokenizer.tokenize_input(merges=merges, text=input_text, vocab=vocab)
    output_seq = tokenizer.tokenize_output(merges=merges, text=output_text, vocab=vocab)

    final_tokenized_seq = input_seq + output_seq
    
    # shifting labels to the right by 1 so that each token predicts the next token, not the same one
    final_tokenized_seq = final_tokenized_seq[:-1] 
    batch_labels = [-100]*(len(input_seq)-1) + output_seq

    assert len(final_tokenized_seq) == len(batch_labels)

    return final_tokenized_seq, batch_labels

def _pad_batch(data, pad_token_id: int):
    # both input and output sequences will be of the same size 
    max_length = max([len(d[0]) for d in data])
    
    input_stack = []
    output_stack = []

    for data_in, data_out in data:
        padding_length = max_length - len(data_in)
        padded_input = data_in + [pad_token_id] * padding_length
        padded_output = data_out + [-100] * padding_length
       
        input_stack.append(torch.tensor(padded_input, device=torch.device("cpu")))
        output_stack.append(torch.tensor(padded_output, device=torch.device("cpu")))

    batch_input = torch.stack(input_stack)
    batch_output = torch.stack(output_stack)

    return batch_input, batch_output

def make_batches(raw_data, pad_token_id: int):
    dataset = []
    k = 0
    while k < len(raw_data):
        batch = raw_data[k:k+BATCH_SIZE]
        batch_input_tokens, batch_output_tokens = _pad_batch(data=batch, pad_token_id=pad_token_id)
        dataset.append([batch_input_tokens, batch_output_tokens])
        k += BATCH_SIZE
    return dataset

# define eval function for intermediate generation
def sft_interm_eval(model: GPT, interval: int, phase: str, user_special_token_id, assistant_special_token_id, end_special_token_id):
    model.eval()
    
    print("*"*100)
    print(f"Generating after {interval} {phase} batches: ")
    
    model.generate(500, tokenizer=tokenizer, vocab=vocab, max_context_length=MAX_LENGTH)
    model.generate_assistant_response(question="Who is Romeo?", tokenizer=tokenizer, merges=merges, vocab=vocab, max_tokens=500,  max_context_length=MAX_LENGTH, user_special_token_id=user_special_token_id, assistant_special_token_id=assistant_special_token_id, end_special_token_id=end_special_token_id)
    
    print("\n")
    print("*"*100)
    
    model.train()

if __name__ == "__main__":
    # load model 
    model = GPT(vocab_size=old_vocab_size, max_context_length=MAX_LENGTH, embedding_size=EMBEDDING_SIZE, num_heads=NUM_HEADS, head_size=HEAD_SIZE, num_decoder_layers=NUM_DECODER_BLOCKS)
    model.load_state_dict(torch.load(project_path("custom_tokenizer_model", "full_transformer_custom_tokenizer_tiny_shakespeare.pt")))

    # initialize new embedding and final linear output projection layer taking into account special tokens
    model.text_embedding_table = update_embeddings(old_text_embeddings=model.text_embedding_table, new_vocab_size=new_vocab_size)
    model.linear_output = update_final_proj_layer(old_linear_proj=model.linear_output, new_vocab_size=new_vocab_size)

    # load training components
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100) # to ignore padded tokens
    optimizer = torch.optim.AdamW(params=model.parameters(), lr=1e-5)

    raw_dataset = []
    
    try:
        with open(project_path("datasets", "sft_shakespeare_dataset", "sft_dataset.jsonl"), mode="r") as f:
            for line in f:
                data_entry = json.loads(s=line)
                input_tokens, output_tokens = dataset_formatter_helper(input_text=data_entry["input"], output_text=data_entry["output"], tokenizer=tokenizer, merges=merges, vocab=vocab)
                raw_dataset.append([input_tokens, output_tokens])
    except Exception as e:
        print(str(e))

    pad_token_id = next((k for k, v in vocab.items() if v == "<pad>"), None)
    user_special_token_id = next((k for k, v in vocab.items() if v == "<user>"), None)
    assistant_special_token_id = next((k for k, v in vocab.items() if v == "<assistant>"), None)
    end_special_token_id = next((k for k, v in vocab.items() if v == "<end>"), None)

    # split again 90-10 and shuffle
    train_raw = raw_dataset[:int(0.9*len(raw_dataset))]
    test_raw = raw_dataset[int(0.9*len(raw_dataset)):]

    random.shuffle(train_raw)
    random.shuffle(test_raw)

    # Making batches
    train_dataset = make_batches(raw_data=train_raw, pad_token_id=pad_token_id)
    test_dataset = make_batches(raw_data=test_raw, pad_token_id=pad_token_id)

    best_test_loss = float('inf')
    num_tries = 0

    for epoch in range(1, 100):

        random.shuffle(train_dataset)
        model.train()
        epoch_train_loss_vals = []
        train_interval = 0
        epoch_test_loss_vals = []

        # going through training batches
        for data_in, data_out in train_dataset:

            optimizer.zero_grad()

            pred = model(data_in.to(DEVICE))

            B, T, C = pred.shape

            loss = loss_fn(pred.view(B*T, C), data_out.to(DEVICE).view(B*T))

            epoch_train_loss_vals.append(loss.item())

            loss.backward()
            # TODO: Add gradient clipping later
            optimizer.step()

            if train_interval % 8000 == 0:
                sft_interm_eval(model=model, interval=train_interval, phase="Train", user_special_token_id=user_special_token_id, assistant_special_token_id=assistant_special_token_id, end_special_token_id=end_special_token_id)
            train_interval += 1

        # going through test batches
        model.eval()
        with torch.no_grad():
            for test_data_in, test_data_out in test_dataset:
                pred = model(test_data_in.to(DEVICE))
                
                B, T, C = pred.shape
                
                loss = loss_fn(pred.view(B*T, C), test_data_out.to(DEVICE).view(B*T))
                
                epoch_test_loss_vals.append(loss.item())

        avg_train_loss = sum(epoch_train_loss_vals)/float(len(epoch_train_loss_vals))
        avg_test_loss = sum(epoch_test_loss_vals)/float(len(epoch_test_loss_vals))

        print("\nEpoch ", epoch, "\nAvg Training loss: ", avg_train_loss, "\nAvg Test Loss: ", avg_test_loss, "\n")
        print("Generate: ")
        model.generate_assistant_response(question="Who is Romeo?", tokenizer=tokenizer, merges=merges, vocab=vocab, max_tokens=500,  max_context_length=MAX_LENGTH, user_special_token_id=user_special_token_id, assistant_special_token_id=assistant_special_token_id, end_special_token_id=end_special_token_id)
        print("\n")

        if avg_test_loss < best_test_loss:
            best_test_loss = avg_test_loss
            print("Saving model....\n\n")
            torch.save(obj=model.state_dict(), f=project_path("custom_tokenizer_model", "sft_custom_tokenizer_tiny_shakespeare.pt"))
            num_tries = 0
        elif num_tries > 0:
            print("Loss did not decrease for 2 times in a row, exiting....\n\n")
            break
        else:
            print("Loss greater than previous epoch, not saving model\n\n")
            num_tries += 1