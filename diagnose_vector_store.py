"""
diagnose_vector_store.py
=========================
Checks whether the enrichment patch actually made it into vector_store/,
WITHOUT needing to download the embedding model or hit the internet --
this reads the FAISS docstore's pickle file directly.

Run this from the same directory as vector_store/:
    python diagnose_vector_store.py
"""

import pickle
import os

PKL_PATH = os.path.join("vector_store", "index.pkl")

if not os.path.exists(PKL_PATH):
    print(f"Could not find {PKL_PATH} -- run this from the same folder as vector_store/")
    raise SystemExit(1)

with open(PKL_PATH, "rb") as f:
    data = pickle.load(f)

# LangChain's FAISS docstore pickle is typically (InMemoryDocstore, index_to_docstore_id)
docstore = data[0] if isinstance(data, tuple) else data
store_dict = getattr(docstore, "_dict", docstore)

print(f"Total chunks in vector_store: {len(store_dict)}\n")

target_sections = {"Driver Pass", "Vehicle Pass", "Seafarer Pass",
                    "Cargo Handling Equipment", "Person Pass — Required Documents"}

found_any = False
for doc_id, doc in store_dict.items():
    section = doc.metadata.get("section", "UNKNOWN")
    if section in target_sections:
        found_any = True
        print("=" * 60)
        print(f"Section: {section}")
        print(f"Chunk length: {len(doc.page_content)} chars")
        print("-" * 60)
        print(doc.page_content)
        print()
        if "Required documents for a" in doc.page_content:
            print(">>> ENRICHMENT PRESENT in this chunk.")
        else:
            print(">>> ENRICHMENT NOT FOUND in this chunk -- patch did not apply here.")
        print()

if not found_any:
    print("None of the target sections were found at all in this vector store.")
    print("Section names actually present:")
    seen = set()
    for doc_id, doc in store_dict.items():
        seen.add(doc.metadata.get("section", "UNKNOWN"))
    for s in sorted(seen):
        print(" -", s)
