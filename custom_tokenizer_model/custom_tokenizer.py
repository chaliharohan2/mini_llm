import json
import sys
from pathlib import Path
import ast
import regex as re

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import project_path
NUM_MERGES = 500
GPT_4_REGEX_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

class Custom_Tokenizer:
    def __init__(self, num_merges: int = None):
        self._vocab_size = None
        self.num_merges = NUM_MERGES if num_merges is None else num_merges

    @property
    def vocab_size(self):
        return self._vocab_size

    @vocab_size.setter
    def vocab_size(self, value):
        if value <= 0:
            raise ValueError(f"Vocab Size cannot be 0 or negative! : {value}")
        self._vocab_size = value
    
    def create_vocab(self, text: str):
        encoded_text = list(text.encode("utf-8"))
        print("Original length: ", len(encoded_text))

        merges, tokens = self._encode(encoded_text=encoded_text, num_merges=self.num_merges)
        print("Length after tokenization: ", len(tokens))

        # take the raw bytes for tokens from 0 to 255 which is range for utf-8
        vocab = {idx: bytes([idx]) for idx in range(256)}

        # add the bytes for merged tokens (which is sum of bytes of merged pair)
        for merge, val in merges.items():
            vocab[val] = vocab[merge[0]] + vocab[merge[1]]

        return merges, vocab, tokens

    def _encode(self, encoded_text: list, num_merges: int):
        tokens = list(encoded_text)
        merges = {}
        j = 256
        while True:
            # only merge up to a certain number of pairs
            if len(merges) == num_merges:
                break

            pair_counts = {}
            for pair in zip(tokens[:-1], tokens[1:]):
                pair_counts[pair] = pair_counts.get(pair, 0) + 1

            top_pair = max(pair_counts, key=pair_counts.get)

            i = 0
            while i < len(tokens)-1:
                if tokens[i] == top_pair[0] and tokens[i+1] == top_pair[1]:
                    tokens[i] = j
                    tokens.pop(i+1)
                    merges[top_pair] = j
                i += 1
            j += 1

        return merges, tokens

    def tokenize(self, merges: dict, text: str):

        tokens = list(text.encode("utf-8"))

        for merge_pair, idx in merges.items():

            i = 0
            while i < len(tokens)-1:
                if tokens[i] == merge_pair[0] and tokens[i+1] == merge_pair[1]:
                    tokens[i] = idx
                    tokens.pop(i+1)
                i += 1

        return tokens

    def decode(self, tokens: list, vocab: dict):

        input_bytes = [vocab[tok] for tok in tokens]

        decoded_str = [inp.decode(encoding="utf-8", errors="replace") for inp in input_bytes]
        return decoded_str

    def train_tokenizer(self, dataset: str):
        print("Training Tokenizer from scratch....")
        merges, vocab, tokenized_dataset = self.create_vocab(text=dataset)
        # save the merges
        saved_merges = {str(k): v for k, v in merges.items()}
        with open(project_path("custom_tokenizer_model", "merges.json"), mode="w") as f:
            json.dump(obj=saved_merges, fp=f, indent=2, ensure_ascii=False)
        # save the vocab
        saved_vocab = {k: str(v) for k, v in vocab.items()}
        with open(project_path("custom_tokenizer_model", "vocab.json"), mode="w") as g:
            json.dump(obj=saved_vocab, fp=g, indent=2, ensure_ascii=False)

        return merges, vocab, tokenized_dataset

    def load_trained_tokenizer(self, dataset: str = None, mode="train"):
        print("Loading trained Tokenizer....")
        # load the merges
        with open("./merges.json", mode="r") as f:
            saved_merges = json.load(fp=f)
        merges = {ast.literal_eval(k): v for k, v in saved_merges.items()}
        # load the vocab
        with open("./vocab.json", mode="r") as g:
            saved_vocab = json.load(fp=g)
        vocab = {int(k): ast.literal_eval(v) for k, v in saved_vocab.items()}

        # get the tokens for the dataset
        tokenized_dataset = ""
        if mode == "train":
            if dataset is None or len(dataset) == 0:
                raise Exception("No text provided in dataset for training")
            tokenized_dataset = self.tokenize(merges=merges, text=dataset)

        return merges, vocab, tokenized_dataset

class Custom_Tokenizer_SFT(Custom_Tokenizer):
    def __init__(self, num_merges = None):
        super().__init__(num_merges)

    def tokenize_input(self, merges: dict, text: str, vocab: dict):
        seq = []
        
        if "<user>" in text:
            # append the user special token
            user_special_token_id = next((k for k, v in vocab.items() if v == "<user>"), None)
            if user_special_token_id is None:
                raise Exception("No <user> token in vocab")
            seq.append(user_special_token_id)

            new_text = text.split("<user>")[1]
            if "<assistant>" in new_text:
                # append the main question tokens 
                main_input_seq_text = new_text.split("<assistant>")[0]
                main_input_seq_tokens = super().tokenize(merges=merges, text=main_input_seq_text)
                for tok in main_input_seq_tokens:
                    seq.append(tok)

                # append the assistant special token
                assistant_special_token_id = next((k for k, v in vocab.items() if v == "<assistant>"), None)
                if assistant_special_token_id is None:
                                raise Exception("No <assistant> token in vocab")
                seq.append(assistant_special_token_id)

                # append the new line token before the start of the output
                end_input_seq_text = new_text.split("<assistant>")[1]
                end_input_seq_tokens = super().tokenize(merges=merges, text=end_input_seq_text)
                for tok in end_input_seq_tokens:
                    seq.append(tok)
    
            else:
                raise Exception("No <assistant> tag in input.")
        else:
            raise Exception("No <user> tag in input.")

        return seq

    def tokenize_output(self, merges: dict, text: str, vocab: dict):
        seq = []
        if "<end>" in text:
            # append main output tokens
            main_output_seq_text = text.split("<end>")[0]
            main_output_seq_tokens = super().tokenize(merges=merges, text=main_output_seq_text)
            for tok in main_output_seq_tokens:
                seq.append(tok)

            # append special end token
            end_special_token_id = next((k for k, v in vocab.items() if v == "<end>"), None)
            if end_special_token_id is None:
                            raise Exception("No <end> token in vocab")
            seq.append(end_special_token_id)
        else:
            raise Exception("No <user> tag in input.")

        return seq

    def load_trained_tokenizer(self, dataset = None, mode="train", new_tokens=[]):
        """
        Loads same vocab as base tokenizer but loads the special tokens like <pad>, <user>, etc
        """
        merges, vocab, tokenized_dataset = super().load_trained_tokenizer(dataset, mode)
        old_vocab_size = len(vocab)
        # add the special tokens
        for tok in new_tokens:
            if tok not in vocab:
                idx = len(vocab)
                vocab[idx] = tok

        return merges, vocab, old_vocab_size

class Custom_Tokenizer_With_Regex:
    def __init__(self, num_merges: int = None):
        self._vocab_size = None
        self.num_merges = NUM_MERGES if num_merges is None else num_merges
        self.regex_compiled_pattern = re.compile(pattern=GPT_4_REGEX_PATTERN)

    def create_vocab(self, text: str):
        chunks = re.findall(pattern=self.regex_compiled_pattern, string=text)
        encoded_text_chunks = [list(t.encode("utf=8")) for t in chunks]
        merges = self._encode(encoded_text_chunks=encoded_text_chunks, num_merges=self.num_merges)

        # take the raw bytes for tokens from 0 to 255 which is range for utf-8
        vocab = {idx: bytes([idx]) for idx in range(256)}

        # add the bytes for merged tokens (which is sum of bytes of merged pair)
        for merge, val in merges.items():
            vocab[val] = vocab[merge[0]] + vocab[merge[1]]

        return merges, vocab

    def _encode(self, encoded_text_chunks: list[list[int]], num_merges: int):
        tokens = list(encoded_text_chunks)
        merges = {}
        j = 256

        while True:
            # only merge up to a certain number of pairs
            if len(merges) == num_merges:
                break

            pair_counts = {}

            for token_chunk in tokens:
                for pair in zip(token_chunk[:-1], token_chunk[1:]):
                    pair_counts[pair] = pair_counts.get(pair, 0) + 1

            top_pair = max(pair_counts, key=pair_counts.get)

            for token_chunk in tokens:
                i = 0
                while i < len(token_chunk)-1:
                    if token_chunk[i] == top_pair[0] and token_chunk[i+1] == top_pair[1]:
                        token_chunk[i] = j
                        token_chunk.pop(i+1)
                    i += 1

            merges[top_pair] = j
            j += 1

        return merges

    def tokenize(self, text: str, merges: dict):
        chunks = re.findall(pattern=self.regex_compiled_pattern, string=text)
        encoded_text_chunks = [list(t.encode("utf-8")) for t in chunks]
        tokens = []
        for chunk in encoded_text_chunks:
            for merge_pair, idx in merges.items():
                i = 0
                while i < len(chunk)-1:
                    if chunk[i] == merge_pair[0] and chunk[i+1] == merge_pair[1]:
                        chunk[i] = idx
                        chunk.pop(i+1)
                    i += 1

            # add all tokens of chunk
            for item in chunk:
                tokens.append(item)
        
        return tokens

    def decode(self, tokens: list, vocab: dict):
        input_bytes = [vocab[tok] for tok in tokens]
        
        decoded_str = [inp.decode(encoding="utf-8", errors="replace") for inp in input_bytes]
        return decoded_str

  
if __name__ == "__main__":
    ##### Comparing Regex vs no-regex approach
    # with open(file=project_path("shakespeare_dataset.txt"), mode="r") as f:
    #     text = f.read()
    # # text = "In response to this incident, we began a large-scale retrospective review of our own cybersecurity evaluations. In particular, we looked for evidence that Claude-like the OpenAI models that accessed Hugging Face-was able to access the internet from within testing environments that should have been sealed off."
    # tokenizer = Custom_Tokenizer(500)
    # tokenizer_with_regex = Custom_Tokenizer_With_Regex(500)

    # ################ using direct approach
    # merges, vocab, tokens = tokenizer.create_vocab(text=text)

    # # save the merges
    # saved_merges = {str(k): v for k, v in merges.items()}
    # with open(project_path("custom_tokenizer_model", "no_regex_merges.json"), mode="w") as f:
    #     json.dump(obj=saved_merges, fp=f, indent=2, ensure_ascii=False)
    # # save the vocab
    # saved_vocab = {k: str(v) for k, v in vocab.items()}
    # with open(project_path("custom_tokenizer_model", "no_regex_vocab.json"), mode="w") as g:
    #     json.dump(obj=saved_vocab, fp=g, indent=2, ensure_ascii=False)

    # ############### using regex approach
    # merges, vocab = tokenizer_with_regex.create_vocab(text=text)

    # # save the merges
    # saved_merges = {str(k): v for k, v in merges.items()}
    # with open(project_path("custom_tokenizer_model", "with_regex_merges.json"), mode="w") as f:
    #     json.dump(obj=saved_merges, fp=f, indent=2, ensure_ascii=False)
    # # save the vocab
    # saved_vocab = {k: str(v) for k, v in vocab.items()}
    # with open(project_path("custom_tokenizer_model", "with_regex_vocab.json"), mode="w") as g:
    #     json.dump(obj=saved_vocab, fp=g, indent=2, ensure_ascii=False)

    # # print(merges)
    # # tokens = tokenizer_with_regex.tokenize(text=text, merges=merges)
    # # print(tokens)
    # # decoded_text = "".join(tokenizer_with_regex.decode(tokens=tokens, vocab=vocab))
    # # print(decoded_text)
    # # print(text == decoded_text)
    ###########################################

    text = "Who is Romeo?"
    tokenizer = Custom_Tokenizer()
    merges, vocab, tokenized_dataset = tokenizer.load_trained_tokenizer(mode="test")
    print(tokenizer.tokenize(merges=merges, text=text))
