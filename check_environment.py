"""
check_environment.py
=====================
One-shot check to find out exactly why the enrichment isn't reaching
your vector store -- run this instead of guessing further.

Run from C:\\Users\\priya\\PORT_GENIE :
    python check_environment.py
"""

import os
import glob
from datetime import datetime

print("=" * 60)
print("CURRENT DIRECTORY")
print("=" * 60)
print(os.getcwd())
print()

print("=" * 60)
print("PDF SOURCE CHECK")
print("=" * 60)
kb_pdf = os.path.join("knowledge_base", "APACS_User_Manual.pdf")
if os.path.exists(kb_pdf):
    print(f"FOUND: {kb_pdf}")
else:
    print(f"NOT FOUND: {kb_pdf}")
    # look for the PDF anywhere else nearby
    hits = glob.glob("**/APACS_User_Manual.pdf", recursive=True)
    if hits:
        print("But a PDF with this name WAS found at:")
        for h in hits:
            print("   -", os.path.abspath(h))
    else:
        print("No APACS_User_Manual.pdf found anywhere under this folder.")
print()

print("=" * 60)
print("V2 CHUNK TEXT FILE CHECK")
print("=" * 60)
v2_hits = glob.glob("**/Vector_store_chunks_v2*", recursive=True)
if v2_hits:
    for h in v2_hits:
        print(f"FOUND: {os.path.abspath(h)}")
else:
    print("NOT FOUND anywhere under this folder: Vector_store_chunks_v2___TXT.txt")
    all_txt = glob.glob("**/*.txt", recursive=True)
    print("\n.txt files that DO exist under this folder:")
    for t in all_txt:
        print("   -", t)
print()

print("=" * 60)
print("VECTOR_STORE FRESHNESS CHECK")
print("=" * 60)
for fname in ["vector_store/index.faiss", "vector_store/index.pkl"]:
    if os.path.exists(fname):
        mtime = datetime.fromtimestamp(os.path.getmtime(fname))
        print(f"{fname}  ->  last modified: {mtime}")
    else:
        print(f"{fname}  ->  NOT FOUND")
print()

print("=" * 60)
print("OTHER vector_store*-NAMED FOLDERS")
print("=" * 60)
for entry in os.listdir("."):
    if os.path.isdir(entry) and "vector_store" in entry.lower():
        print(" -", entry)

print()
print("=" * 60)
print("SUMMARY")
print("=" * 60)
print("Send the full output above back -- it will show exactly which")
print("file is missing or which vector_store folder is actually being")
print("used, so the enrichment can be applied to the right one.")
