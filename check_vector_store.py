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

print("\n========================================")
print("CHECKING DRIVER PASS CHUNK")
print("========================================")

found = False

for doc in db.docstore._dict.values():

    section = doc.metadata.get("section", "")

    if section == "Driver Pass":

        found = True

        print("\nSECTION:")
        print(section)

        print("\nCONTENT:")
        print(doc.page_content)

        print("\n========================================")

if not found:
    print("Driver Pass section was NOT found.")