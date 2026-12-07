"""Nightly profile: build a --max-docs subset collection by copying points (vectors + payload) from a
complete collection of the same dataset and model, instead of re-embedding. Same passage ids, same
vectors; the subset run then uses --reuse-index and only queries.

    python3 -m ragathome.subset miracl-fr 13407 rah_miracl_fr_all_baseline rah_miracl_fr_13407_baseline
"""
import argparse
import sys

from . import datasets
from .baseline import BASELINE_ENV, point_id


def copy_subset(client, source, target, ids, batch=256):
    from qdrant_client import models
    info = client.get_collection(source).config.params
    if not client.collection_exists(target):
        client.create_collection(target, vectors_config=info.vectors, sparse_vectors_config=info.sparse_vectors,
                                 on_disk_payload=info.on_disk_payload)
        client.create_payload_index(target, "doc_id", models.PayloadSchemaType.KEYWORD)
    copied = 0
    for i in range(0, len(ids), batch):
        points = client.retrieve(source, ids[i:i + batch], with_payload=True, with_vectors=True)
        client.upsert(target, [models.PointStruct(id=p.id, vector=p.vector, payload=p.payload) for p in points],
                      wait=True)
        copied += len(points)
    return copied


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset")
    parser.add_argument("max_docs", type=int)
    parser.add_argument("source")
    parser.add_argument("target")
    args = parser.parse_args(argv)
    if not (args.source.startswith("rah_") and args.target.startswith("rah_")):
        raise ValueError("V2 collections must be prefixed rah_")
    docs, _ = datasets.load(args.dataset, "validation", args.max_docs)
    ids = [point_id(p) for p in datasets.chunk_docs(docs)]
    from qdrant_client import QdrantClient
    client = QdrantClient(url=BASELINE_ENV["QDRANT_HOST"], timeout=120)
    n = copy_subset(client, args.source, args.target, ids)
    # Missing points (source incomplete) are left for the harness to embed with --reuse-index.
    print(f"{args.target}: {n} / {len(ids)} passages copied from {args.source}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
