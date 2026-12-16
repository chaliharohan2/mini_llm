# mini_llm

Building a small language model from scratch in PyTorch, to understand how each part of an LLM works by writing it myself. The language models are all trained on Shakespeare.

## Models

- **Simple model** (`simple_model.py`): a single linear layer learning `y = 2x + 1`, to get the training loop right first.
- **Bigram model** (`char_level_model/bigram_model_shakespeare.py`): character level, where each character predicts the next.
- **Simple transformer** (`simple_transformer.py`): one self-attention head with a feed-forward layer.
- **Full transformer** (`char_level_model/full_transformer.py`): a GPT-style decoder with multi-head causal attention, stacked decoder blocks, residual connections and layer norm.
- **SFT** (`char_level_model/sft.py`): supervised fine-tuning of the transformer on a small Shakespeare instruction set.
- **Custom tokenizer model** (`custom_tokenizer_model/`): the same transformer and SFT, using my own tokenizer instead of characters.
- **Mixture of experts** (`moe_model/`): the transformer with its feed-forward layer replaced by a mixture of experts. Work in progress.

## Custom tokenizer

`custom_tokenizer_model/custom_tokenizer.py` is a byte-pair encoding (BPE) tokenizer written from scratch. It starts from raw bytes, repeatedly finds the most frequent adjacent pair of tokens and merges it into a new token, up to a set number of merges. A second version first splits the text into words, numbers and punctuation using the GPT-4 regex pattern, so merges never cross a word boundary.

## Mixture of experts

Instead of one feed-forward network in each block, there are several "experts" and a small router. For each token, the router scores the experts and sends the token to the best one, so different experts can specialise while each token only uses one expert's compute.

## Running

Copy `.env.example` to `.env` and set the model size, batch size and dataset, then:

```bash
pip install -r requirements.txt
python char_level_model/full_transformer.py
```
