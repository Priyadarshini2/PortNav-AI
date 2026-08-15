"""
ingest.py
=========
Builds the FAISS vector store for PortGENIE's RAG pipeline using
SECTION-AWARE chunking instead of plain fixed-size character splitting.

Why section-aware chunking:
----------------------------
Plain RecursiveCharacterTextSplitter cuts text every ~1000 characters
regardless of topic boundaries. This can split a single topic (e.g.
"Driver Pass") across two unrelated chunks, hurting retrieval accuracy
- the chunk FAISS finds for a question may only contain HALF the answer.

This script instead splits the PDF at its own section headers first
(e.g. "Driver Pass", "Vehicle Pass", "Blacklisting", "FAQs"), so each
chunk is a complete, self-contained topic. A character-based splitter
is then applied ONLY as a fallback for sections that are still too
large for a single chunk — EXCEPT for the FAQs section, which gets its
own special per-question splitter (see split_faqs_into_qa_chunks below),
since character-count splitting mixes unrelated Q&A pairs together and
hurts retrieval precision for specific FAQ lookups.

Additional fixes baked into this version:
- Sections with duplicate titles (e.g. "Driver Pass" appearing once as
  a table row and once as the real heading) are MERGED into one chunk.
- Header-only "umbrella" sections with no real content of their own
  (e.g. "Documents Required per Pass Type") are SKIPPED entirely, since
  their bare title text can otherwise out-compete real content chunks
  in similarity search.
- Short, fact-only "required documents" sections (Driver Pass, Vehicle
  Pass, Seafarer Pass, Cargo Handling Equipment, Person Pass) are
  ENRICHED with a natural-language restatement of their content, so
  their wording overlaps better with how users actually phrase
  questions like "what documents are required for a Driver Pass?".
  Without this, these terse bullet-list chunks can be out-ranked in
  similarity search by longer, unrelated chunks that happen to share
  more surface vocabulary with the query (see enrich_document_list_chunk
  below for the full explanation).

Run this whenever you update the source PDF:
    python ingest.py
"""

import os
import re
import logging
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

# =====================================================
# CONFIGURATION
# =====================================================
PDF_PATH = os.path.join("knowledge_base", "APACS_User_Manual.pdf")
VECTOR_STORE_DIR = "vector_store"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# Fallback splitter settings — only used if a single (non-FAQ) section
# is too large for one chunk
MAX_SECTION_SIZE = 1200
SECTION_OVERLAP = 150

# Sections whose body is shorter than this are treated as empty
# "umbrella" headers with no real content of their own, and are
# skipped as standalone chunks.
MIN_CHUNK_BODY_LENGTH = 10

# =====================================================
# KNOWN SECTION HEADERS (from the APACS User Manual structure)
# Each of these appears as a standalone line in the source PDF and
# marks the start of a new topic. Update this list if the manual's
# structure changes.
# =====================================================
SECTION_HEADERS = [
    "Product Overview", "Key Features", "Who Can Use APACS",
    "Registered Company Users", "Vendors and Contractors", "VVIP Visitors",
    "Bulk / Group Visitors", "Company Registration",
    "Company Registration — Required Documents",
    "Types of Passes", "Pass Duration Options", "Submission and Approval",
    "Documents Required per Pass Type", "Person Pass — Required Documents",
    "Driver Pass", "Vehicle Pass", "Seafarer Pass", "Cargo Handling Equipment",
    "Police Verification Certificate (PVC)", "Vehicle Pass – Additional Rules",
    "Master List", "Vendor Pass", "VVIP Pass", "Bulk Pass (Groups)",
    "Bulk Pass — Team Lead Requirement", "Material Movement Pass",
    "Types of Material Passes", "How Material Passes Work", "Payment",
    "Pass Charges (Indicative Rates)", "Cargo Handling Equipment Pass Fee",
    "Wallet Features", "Exemptions from Pass Fees", "Gate Entry and Exit",
    "What Is Displayed at the Gate", "For Individuals / Drivers", "For Vehicles",
    "Cancelling a Pass", "Overstay and Penalties", "Blacklisting", "FAQs",
    "Limitations and Notes",
]

# =====================================================
# NEW: sections that are short, fact-only document lists and benefit
# from a natural-language restatement (see enrich_document_list_chunk).
# Extend this if you add new pass types with the same terse-list pattern.
# =====================================================
DOCUMENT_LIST_SECTIONS = {
    "Driver Pass",
    "Vehicle Pass",
    "Seafarer Pass",
    "Cargo Handling Equipment",
    "Person Pass — Required Documents",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - [%(levelname)s] - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)


def load_and_clean_pdf(pdf_path):
    """Load the PDF and merge all pages into one cleaned text block."""
    if not os.path.exists(pdf_path):
        logging.error(f"PDF not found: {pdf_path}")
        return None

    logging.info(f"Loading PDF: {pdf_path}")
    loader = PyPDFLoader(pdf_path)
    pages = loader.load()
    logging.info(f"Loaded {len(pages)} page(s)")

    full_text = "\n\n".join(p.page_content for p in pages)

    # Clean PDF-extraction artifacts: null bytes from broken bullet/number
    # glyphs, and excessive blank lines.
    full_text = full_text.replace("\u0000", "")
    full_text = re.sub(r"\n{3,}", "\n\n", full_text)

    return full_text


def split_by_sections(full_text, headers):
    """
    Split text at known section header lines, so each resulting chunk
    is one complete topic instead of an arbitrary character-count slice.
    """
    pattern = "|".join(re.escape(h) for h in headers)
    raw_splits = re.split(f"(?=^(?:{pattern})$)", full_text, flags=re.MULTILINE)
    sections = [s.strip() for s in raw_splits if s.strip()]
    logging.info(f"Split into {len(sections)} section(s) using known headers.")
    return sections


def split_faqs_into_qa_chunks(faq_body_text):
    """
    Special-cased splitter for the FAQs section body. Instead of cutting
    every MAX_SECTION_SIZE characters (which mixes multiple unrelated
    Q&A pairs into one chunk, or splits a single Q&A in half across two
    chunks), this splits on each "Q:" marker so every question+answer
    becomes its own self-contained chunk. This makes retrieval precise
    for specific FAQ lookups (e.g. "can the same company have multiple
    logins") instead of returning a chunk that happens to blend several
    unrelated questions together.
    """
    # (?=Q:\s) is a lookahead so "Q:" stays attached to the following
    # chunk rather than being consumed by the split itself.
    raw_qa_splits = re.split(r"(?=Q:\s)", faq_body_text)
    qa_chunks = [
        qa.strip() for qa in raw_qa_splits
        if qa.strip() and qa.strip().startswith("Q:")
    ]
    return qa_chunks

def enrich_document_list_chunk(title, body):
    """
    Enrich short document-list sections with natural-language
    wording to improve semantic retrieval.

    Original APACS content is preserved.
    """

    if title not in DOCUMENT_LIST_SECTIONS:
        return title + "\n" + body

    # Clean bullet characters and extra spaces
    clean_body = (
        body
        .replace("●", " ")
        .replace("•", " ")
        .replace("▪", " ")
    )

    clean_body = " ".join(clean_body.split())

    # Section-specific natural-language descriptions
    descriptions = {

        "Driver Pass":
            "Required documents for a Driver Pass include "
            "Aadhaar Card Number and Driving Licence Number.",

        "Vehicle Pass":
            "Required documents for a Vehicle Pass include "
            "vehicle registration and fitness-related documents.",

        "Seafarer Pass":
            "Required documents and information for a Seafarer Pass "
            "are provided in this section.",

        "Cargo Handling Equipment":
            "Required documents and information for Cargo Handling "
            "Equipment are provided in this section.",

        "Person Pass — Required Documents":
            "Required documents for a Person Pass are provided "
            "in this section."
    }

    restatement = descriptions.get(
        title,
        f"Required information for {title}: {clean_body}"
    )

    return (
        f"{title}\n\n"
        f"{restatement}\n\n"
        f"{body}"
    )

def finalize_chunks(sections):
    """
    Convert sections into LangChain Document chunks.

    - Sections that share the same title (e.g. "Driver Pass" appearing
      once as a table row and once as the real heading before its
      document list) are MERGED into a single chunk first, so retrieval
      never has to choose between two competing partial chunks for the
      same topic.
    - Header-only "umbrella" sections with no real content of their own
      (e.g. "Documents Required per Pass Type") are SKIPPED as standalone
      chunks.
    - The "FAQs" section is split into one chunk PER QUESTION instead of
      by character count, for precise retrieval of specific FAQ answers.
    - Short, fact-only "required documents" sections are enriched with a
      natural-language restatement (see enrich_document_list_chunk).
    - Any other section still too large after merging gets split with a
      character-based fallback splitter, tagged with its section title.
    """
    fallback_splitter = RecursiveCharacterTextSplitter(
        chunk_size=MAX_SECTION_SIZE,
        chunk_overlap=SECTION_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

    # --- Step 1: group sections by title, preserving first-seen order ---
    merged = {}
    order = []
    for section in sections:
        title_line = section.split("\n")[0].strip()
        if title_line not in merged:
            merged[title_line] = []
            order.append(title_line)
        merged[title_line].append(section)

    # --- Step 2: log any merges so it's visible at ingest time ---
    for title in order:
        if len(merged[title]) > 1:
            logging.info(
                f"Merging {len(merged[title])} sections sharing the title "
                f"'{title}' into a single chunk (was previously split across "
                f"competing chunks)."
            )

    # --- Step 3: build final chunks from merged section groups ---
    chunks = []
    skipped_titles = []
    enriched_titles = []
    for title in order:
        bodies = []
        for occurrence in merged[title]:
            lines = occurrence.split("\n", 1)
            body = lines[1].strip() if len(lines) > 1 else ""
            if body:
                bodies.append(body)

        full_body_text = "\n".join(bodies).strip()

        if len(full_body_text) < MIN_CHUNK_BODY_LENGTH:
            skipped_titles.append(title)
            continue

        if title == "FAQs":
            # Special case: one chunk per Q&A pair instead of arbitrary
            # character-count splitting.
            qa_chunks = split_faqs_into_qa_chunks(full_body_text)
            logging.info(f"Split 'FAQs' into {len(qa_chunks)} individual Q&A chunks.")
            for qa in qa_chunks:
                chunks.append(Document(
                    page_content=qa,
                    metadata={"section": "FAQs"}
                ))
            continue

        # NEW: natural-language enrichment for short document-list sections
        full_section_text = enrich_document_list_chunk(title, full_body_text)
        if title in DOCUMENT_LIST_SECTIONS:
            enriched_titles.append(title)

        if len(full_section_text) <= MAX_SECTION_SIZE:
            chunks.append(Document(
                page_content=full_section_text,
                metadata={"section": title}
            ))
        else:
            sub_chunks = fallback_splitter.split_text(full_section_text)
            for sub in sub_chunks:
                chunks.append(Document(
                    page_content=sub,
                    metadata={"section": title}
                ))

    if skipped_titles:
        logging.info(
            f"Skipped {len(skipped_titles)} header-only section(s) with no "
            f"real content (umbrella titles, not standalone topics): "
            f"{skipped_titles}"
        )

    if enriched_titles:
        logging.info(
            f"Enriched {len(enriched_titles)} short document-list section(s) "
            f"with a natural-language restatement for better retrieval: "
            f"{enriched_titles}"
        )

    return chunks


def preview_chunks(chunks, n=5):
    """Print sample chunks so chunking quality can be verified."""
    print("\n" + "=" * 60)
    print(f"SAMPLE CHUNKS (showing first {min(n, len(chunks))} of {len(chunks)})")
    print("=" * 60)
    for i, chunk in enumerate(chunks[:n]):
        print(f"\n--- Chunk {i + 1} | Section: {chunk.metadata.get('section', 'N/A')} ---")
        print(f"Length: {len(chunk.page_content)} chars")
        preview = chunk.page_content[:250]
        print(preview + ("..." if len(chunk.page_content) > 250 else ""))
    print("\n" + "=" * 60 + "\n")


def build_vector_store(chunks):
    """Generate embeddings for each chunk and build/save the FAISS index."""
    logging.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    logging.info("Generating embeddings and building FAISS index...")
    db = FAISS.from_documents(chunks, embeddings)

    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    db.save_local(VECTOR_STORE_DIR)
    logging.info(f"Vector store saved to: {VECTOR_STORE_DIR}/")


def main():
    logging.info("=" * 60)
    logging.info("PortGENIE — Section-Aware RAG Ingestion Pipeline")
    logging.info("=" * 60)

    full_text = load_and_clean_pdf(PDF_PATH)
    if not full_text:
        logging.error("No text extracted. Aborting.")
        return

    sections = split_by_sections(full_text, SECTION_HEADERS)
    if not sections:
        logging.error("No sections found. Check SECTION_HEADERS matches your PDF. Aborting.")
        return

    chunks = finalize_chunks(sections)
    logging.info(f"Created {len(chunks)} final chunk(s) total "
                 f"(1 chunk per section, FAQs split per question, "
                 f"oversized sections split further).")

    preview_chunks(chunks, n=5)

    build_vector_store(chunks)

    logging.info("=" * 60)
    logging.info("Ingestion complete! Each chunk now corresponds to a complete")
    logging.info("topic from the manual (e.g. 'Driver Pass', 'Blacklisting'),")
    logging.info("or a single Q&A pair for FAQs, so the chatbot retrieves")
    logging.info("whole, precise answers instead of partial or mixed-topic")
    logging.info("text fragments.")
    logging.info("=" * 60)


if __name__ == "__main__":
    main()