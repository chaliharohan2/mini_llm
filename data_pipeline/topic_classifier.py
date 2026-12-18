"""Topic classifier for documents without a subject label.

Many Cosmopedia prompts look like: Here is an extract from a webpage: "<web text>" ...
write a textbook unit ... as part of "HISTORY / Europe / France". The generated text is
written about that subject, so (generated text, subject) pairs are clean training data.
The web extract is only loosely related to the subject (it was retrieved by search), but
including it teaches the model web-page vocabulary. We train one hashed n-gram linear
classifier on both and use it to label FineWeb-Edu pages and the Cosmopedia samples
whose prompts have no subject.
"""
import json

import joblib
import numpy as np
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier
from sklearn.pipeline import make_pipeline

from .settings import CACHE_DIR, CANDIDATES_DIR, COSMOPEDIA, SEED
from .taxonomy import seed_snippet, topic_from_path, topic_group, topic_path_from_prompt

MODEL_PATH = CACHE_DIR / "topic_classifier.joblib"
METRICS_PATH = CACHE_DIR / "topic_classifier_metrics.json"
MAX_CHARS = 2000


def _labeled_examples(limit: int):
    generated, extracts, labels = [], [], []
    for chunk in sorted((CANDIDATES_DIR / COSMOPEDIA).glob("chunk_*.parquet")):
        for batch in pq.ParquetFile(chunk).iter_batches(batch_size=10_000, columns=["prompt", "text"]):
            for prompt, text in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                path = topic_path_from_prompt(prompt)
                topic = topic_from_path(path) if path else None
                snippet = seed_snippet(prompt) if topic else None
                if snippet:
                    generated.append(text[:MAX_CHARS])
                    extracts.append(snippet[:MAX_CHARS])
                    labels.append(topic)
            if len(labels) >= limit:
                return generated[:limit], extracts[:limit], labels[:limit]
    return generated, extracts, labels


def _accuracy(model, texts, labels) -> tuple[float, float]:
    pred = model.predict(texts)
    fine = float(np.mean(pred == np.array(labels)))
    coarse = float(np.mean([topic_group(p) == topic_group(t) for p, t in zip(pred, labels)]))
    return round(fine, 4), round(coarse, 4)


def train(n_train: int = 150_000, n_test: int = 10_000):
    generated, extracts, labels = _labeled_examples(n_train + n_test)
    order = np.random.default_rng(SEED).permutation(len(labels))
    test, tr = order[:n_test], order[n_test:]

    model = make_pipeline(
        HashingVectorizer(n_features=2 ** 19, ngram_range=(1, 2), alternate_sign=False, norm=None,
                          stop_words="english", dtype=np.float32),
        TfidfTransformer(sublinear_tf=True),
        SGDClassifier(loss="modified_huber", alpha=1e-5, max_iter=30, tol=1e-4, n_jobs=8, random_state=SEED),
    )
    model.fit([generated[i] for i in tr] + [extracts[i] for i in tr], [labels[i] for i in tr] * 2)

    test_labels = [labels[i] for i in test]
    gen_acc = _accuracy(model, [generated[i] for i in test], test_labels)
    ext_acc = _accuracy(model, [extracts[i] for i in test], test_labels)
    metrics = {
        "train_documents": len(tr), "test_documents": len(test), "n_topics": len(set(labels)),
        "test_accuracy_generated_topic": gen_acc[0], "test_accuracy_generated_group": gen_acc[1],
        "test_accuracy_web_extract_topic": ext_acc[0], "test_accuracy_web_extract_group": ext_acc[1],
    }
    joblib.dump(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print("topic classifier:", metrics)
    return model


def load_or_train():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return train()


if __name__ == "__main__":
    train()
