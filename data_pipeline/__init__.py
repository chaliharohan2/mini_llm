"""Data pipeline for a 10M-document subset of HuggingFaceTB/smollm-corpus.

    python -m data_pipeline.download        # 1. random candidate pool from HF + Software Heritage
    python -m data_pipeline.select_samples  # 2. diversity-weighted selection -> final shards
    python -m data_pipeline.tokenize_data   # 3. tiktoken o200k_base -> train.bin / val.bin
    python -m data_pipeline.report          # 4. stats report + random-sample HTML viewer

Training code only needs `data_pipeline.data` (get_batch / iterate_batches / encode / decode).
"""
