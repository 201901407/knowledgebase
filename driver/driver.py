"""Model driver (ADR-0006 section 8): embeds and reranks the exact texts it is given.

No logic lives here. Searchable texts, the query instruction, candidate lists and every other
decision come from kb (Go). The driver's only choices are about execution: inputs are sorted by
token length into batches, and inputs over a model's 512-token limit are truncated and counted.

Protocol: one JSON object per line on stdin, one reply per line on stdout.
  start-up reply   {"ready": true, "models": {...}, "versions": {...}, "device": "mps"|"cpu"}
  {"op": "embed", "texts": [...]}                -> {"vectors": [[...], ...], "truncated": n}
  {"op": "rerank", "query": q, "texts": [...]}   -> {"scores": [...], "truncated": n}
  any failure                                    -> {"error": "..."} and a non-zero exit
Usage: python -I driver/driver.py <models_dir> [reranker_dir_name]
"""
import json
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "1"  # local files only; nothing is downloaded at run time
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch  # noqa: E402
import transformers  # noqa: E402
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

EMBEDDER = "BAAI_bge-base-en-v1.5"
DEFAULT_RERANKER = "BAAI_bge-reranker-large"  # ADR-0007 section 7
MAX_LEN = 512
BATCH = 16


def load(path, cls):
    if os.path.exists(os.path.join(path, "pytorch_model.bin")):
        raise RuntimeError(f"{path}: pickle weights present; only safetensors are allowed")
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model = cls.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_safetensors=True)
    return tok, model


def check_pooling(path):
    # The embedder's own config must say CLS pooling followed by L2 normalisation (ADR-0006 section 1).
    pool = json.load(open(os.path.join(path, "1_Pooling", "config.json")))
    modules = [m["type"] for m in json.load(open(os.path.join(path, "modules.json")))]
    if not pool.get("pooling_mode_cls_token") or "sentence_transformers.models.Normalize" not in modules:
        raise RuntimeError(f"{path}: expected CLS pooling with normalisation")


def batches(lengths):
    """Index batches over inputs sorted by length (stable, so equal lengths keep input order)."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    return [order[i:i + BATCH] for i in range(0, len(order), BATCH)]


def main():
    root = sys.argv[1]
    reranker = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_RERANKER
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    emb_path, rer_path = os.path.join(root, EMBEDDER), os.path.join(root, reranker)
    check_pooling(emb_path)
    etok, emodel = load(emb_path, AutoModel)
    rtok, rmodel = load(rer_path, AutoModelForSequenceClassification)
    emodel.to(device).eval()
    rmodel.to(device).eval()
    if rmodel.config.num_labels != 1:
        raise RuntimeError("reranker must output one relevance logit")

    revisions = {n: open(os.path.join(root, n, "REVISION")).read().strip() for n in (EMBEDDER, reranker)}
    send({"ready": True, "models": {"embedder": revisions[EMBEDDER], "reranker": revisions[reranker]},
          "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                       "python": sys.version.split()[0]},
          "device": device.type})

    for line in sys.stdin:
        req = json.loads(line)
        if req["op"] == "embed":
            send(embed(etok, emodel, device, req["texts"]))
        elif req["op"] == "rerank":
            send(rerank(rtok, rmodel, device, req["query"], req["texts"]))
        else:
            raise RuntimeError(f"unknown op {req['op']!r}")


@torch.inference_mode()
def embed(tok, model, device, texts):
    lengths = [len(ids) for ids in tok(texts, add_special_tokens=True)["input_ids"]]
    out = [None] * len(texts)
    for idx in batches(lengths):
        enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=MAX_LEN, return_tensors="pt")
        hidden = model(**{k: v.to(device) for k, v in enc.items()}).last_hidden_state
        vecs = torch.nn.functional.normalize(hidden[:, 0], p=2, dim=1).float().cpu().tolist()
        for i, v in zip(idx, vecs):
            out[i] = v
    return {"vectors": out, "truncated": sum(n > MAX_LEN for n in lengths)}


@torch.inference_mode()
def rerank(tok, model, device, query, texts):
    lengths = [len(ids) for ids in tok([query] * len(texts), texts, add_special_tokens=True)["input_ids"]]
    out = [None] * len(texts)
    for idx in batches(lengths):
        enc = tok([query] * len(idx), [texts[i] for i in idx], padding=True, truncation="only_second",
                  max_length=MAX_LEN, return_tensors="pt")
        logits = model(**{k: v.to(device) for k, v in enc.items()}).logits[:, 0].float().cpu().tolist()
        for i, s in zip(idx, logits):
            out[i] = s
    return {"scores": out, "truncated": sum(n > MAX_LEN for n in lengths)}


def send(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # report, then fail loudly; kb treats this as a failed command
        send({"error": f"{type(e).__name__}: {e}"})
        sys.exit(1)
