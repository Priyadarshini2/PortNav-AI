from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

db = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

print("\n" + "=" * 70)
print("FAQ CHUNKS STORED IN FAISS")
print("=" * 70)

count = 0

for doc_id, doc in db.docstore._dict.items():

    section = doc.metadata.get("section", "")

    if section == "FAQs":

        count += 1

        print(f"\nFAQ CHUNK #{count}")
        print("-" * 70)

        print("Document ID:")
        print(doc_id)

        print("\nMetadata:")
        print(doc.metadata)

        print("\nContent:")
        print(doc.page_content)

        print("-" * 70)

print(f"\nTotal FAQ chunks found: {count}")