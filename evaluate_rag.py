# ============================================================
# PortGENIE / PortNav AI
# FINAL GROUND-TRUTH RAG RETRIEVAL EVALUATION
#
# Metrics:
#   1. Precision@K
#   2. Recall@K
#   3. Hit Rate@K
#   4. Mean Reciprocal Rank (MRR)
#
# Evaluation Method:
# FAISS retrieval results are compared against a manually
# curated APACS ground-truth dataset.
#
# FAQ chunks are identified using their actual question text
# instead of treating every "FAQs" chunk as relevant.
# ============================================================

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings


# ============================================================
# 1. LOAD THE SAME EMBEDDING MODEL USED BY PORTGENIE
# ============================================================

print("=" * 78)
print("PORTGENIE / PORTNAV AI - RAG RETRIEVAL EVALUATION")
print("=" * 78)

print("\nLoading embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

print("Loading FAISS vector store...")

db = FAISS.load_local(
    "vector_store",
    embeddings,
    allow_dangerous_deserialization=True
)

print("FAISS vector store loaded successfully.")


# ============================================================
# 2. MANUALLY CURATED GROUND-TRUTH DATASET
#
# Normal sections:
#     section:<section name>
#
# FAQ chunks:
#     faq:<actual FAQ question>
#
# This prevents unrelated FAQ chunks from being counted
# as relevant simply because their metadata section is "FAQs".
# ============================================================

test_cases = [

    # --------------------------------------------------------
    # DRIVER PASS
    # --------------------------------------------------------
    {
        "question":
            "What documents are required for a Driver Pass?",

        "relevant_labels": {
            "section:driver pass"
        }
    },


    # --------------------------------------------------------
    # VEHICLE PASS
    # --------------------------------------------------------
    {
        "question":
            "What documents are required for a Vehicle Pass?",

        "relevant_labels": {
            "section:vehicle pass",
            "section:for vehicles"
        }
    },


    # --------------------------------------------------------
    # VENDOR PASS
    # --------------------------------------------------------
    {
        "question":
            "How do I apply for a vendor pass?",

        "relevant_labels": {
            "section:vendor pass",
            "faq:how do i apply for a vendor pass?"
        }
    },


    # --------------------------------------------------------
    # PASS DELIVERY
    # --------------------------------------------------------
    {
        "question":
            "How do I receive my pass?",

        "relevant_labels": {
            "faq:how do i receive my pass?",
            "section:submission and approval"
        }
    },


    # --------------------------------------------------------
    # REGISTRATION REVERTED
    # --------------------------------------------------------
    {
        "question":
            "What happens if my registration is reverted?",

        "relevant_labels": {
            "faq:what happens if my registration is reverted?"
        }
    },


    # --------------------------------------------------------
    # QR SCANNER ISSUE
    # --------------------------------------------------------
    {
        "question":
            "What should I do if the QR code cannot be scanned?",

        "relevant_labels": {
            "faq:what if the qr scanner cannot read my pass at the gate?",
            "section:gate entry and exit"
        }
    },


    # --------------------------------------------------------
    # PASS CANCELLATION
    # --------------------------------------------------------
    {
        "question":
            "Can I cancel an active pass?",

        "relevant_labels": {
            "section:cancelling a pass",
            "faq:can i cancel an active pass and get a refund?"
        }
    },


    # --------------------------------------------------------
    # OVERSTAY
    # --------------------------------------------------------
    {
        "question":
            "What happens if I overstay?",

        "relevant_labels": {
            "section:overstay and penalties",
            "faq:what do i do if i have an overstay penalty?"
        }
    },


    # --------------------------------------------------------
    # SEAFARER PASS
    # --------------------------------------------------------
    {
        "question":
            "What is a Seafarer Pass?",

        "relevant_labels": {
            "section:seafarer pass",
            "section:types of passes"
        }
    },


    # --------------------------------------------------------
    # MATERIAL MOVEMENT PASS
    # --------------------------------------------------------
    {
        "question":
            "What is a Material Movement Pass?",

        "relevant_labels": {
            "section:material movement pass",
            "section:types of passes",
            "section:types of material passes"
        }
    }
]


# ============================================================
# 3. TEXT NORMALIZATION
# ============================================================

def normalize_text(text):
    """
    Normalize text for reliable comparison.

    - Convert to lowercase
    - Remove leading/trailing spaces
    - Collapse multiple spaces/newlines
    """

    if not text:
        return ""

    return " ".join(
        text.strip().lower().split()
    )


# ============================================================
# 4. CREATE UNIQUE DOCUMENT LABEL
#
# Normal document example:
#     section:driver pass
#
# FAQ example:
#     faq:how do i receive my pass?
# ============================================================

def get_document_label(doc):

    section = normalize_text(
        doc.metadata.get("section", "")
    )

    # --------------------------------------------------------
    # FAQ CHUNK
    # --------------------------------------------------------

    if section == "faqs":

        content = doc.page_content.strip()

        # Expected FAQ structure:
        #
        # Q: How do I receive my pass? A: ...
        #
        # Extract everything between Q: and A:
        # ----------------------------------------------------

        if content.startswith("Q:") and "A:" in content:

            question_part = content.split(
                "A:",
                1
            )[0]

            question_part = question_part.replace(
                "Q:",
                "",
                1
            )

            faq_question = normalize_text(
                question_part
            )

            return f"faq:{faq_question}"

        # Fallback if FAQ structure is unexpected
        return "faq:unknown"


    # --------------------------------------------------------
    # NORMAL SECTION
    # --------------------------------------------------------

    return f"section:{section}"


# ============================================================
# 5. EVALUATE RAG RETRIEVAL AT A GIVEN K
# ============================================================

def evaluate_at_k(k):

    precision_scores = []
    recall_scores = []
    hit_scores = []
    reciprocal_rank_scores = []

    print("\n")
    print("=" * 78)
    print(f"GROUND-TRUTH RETRIEVAL EVALUATION @ K = {k}")
    print("=" * 78)


    # ========================================================
    # PROCESS EACH TEST QUESTION
    # ========================================================

    for query_number, case in enumerate(
        test_cases,
        start=1
    ):

        question = case["question"]

        relevant_labels = {
            normalize_text(label)
            for label in case["relevant_labels"]
        }


        # ----------------------------------------------------
        # RETRIEVE TOP-K DOCUMENTS FROM FAISS
        # ----------------------------------------------------

        results = db.similarity_search_with_score(
            question,
            k=k
        )


        retrieved_labels = []

        unique_relevant_retrieved = set()

        first_relevant_rank = None


        print("\n" + "-" * 78)

        print(
            f"QUESTION {query_number}: "
            f"{question}"
        )

        print("-" * 78)

        print("\nGround-Truth Relevant Labels:")

        for label in sorted(relevant_labels):
            print(f"  - {label}")


        print("\nFAISS Retrieval Results:")


        # ====================================================
        # CHECK EACH RETRIEVED DOCUMENT
        # ====================================================

        for rank, (doc, score) in enumerate(
            results,
            start=1
        ):

            label = get_document_label(doc)

            normalized_label = normalize_text(label)

            retrieved_labels.append(
                normalized_label
            )


            # ------------------------------------------------
            # CHECK RELEVANCE
            # ------------------------------------------------

            is_relevant = (
                normalized_label
                in relevant_labels
            )


            if is_relevant:

                unique_relevant_retrieved.add(
                    normalized_label
                )

                if first_relevant_rank is None:
                    first_relevant_rank = rank


            section = doc.metadata.get(
                "section",
                "UNKNOWN"
            )


            print(
                f"Rank {rank:<2} | "
                f"Distance: {score:.4f} | "
                f"Section: {section:<30} | "
                f"Relevant: {is_relevant}"
            )

            print(
                f"         Label: {label}"
            )


        # ====================================================
        # PRECISION@K
        #
        # Number of relevant retrieved results
        # -------------------------------------
        # K
        # ====================================================

        relevant_result_count = sum(

            1

            for label in retrieved_labels

            if label in relevant_labels

        )


        precision = (
            relevant_result_count / k
        )


        # ====================================================
        # RECALL@K
        #
        # Unique relevant ground-truth labels retrieved
        # ---------------------------------------------
        # Total number of relevant ground-truth labels
        # ====================================================

        total_relevant = len(
            relevant_labels
        )


        if total_relevant > 0:

            recall = (
                len(unique_relevant_retrieved)
                /
                total_relevant
            )

        else:

            recall = 0


        # ====================================================
        # HIT RATE@K
        #
        # 1 = At least one relevant result found
        # 0 = No relevant result found
        # ====================================================

        hit = (
            1
            if relevant_result_count > 0
            else 0
        )


        # ====================================================
        # RECIPROCAL RANK
        #
        # RR = 1 / rank of first relevant result
        # ====================================================

        if first_relevant_rank is not None:

            reciprocal_rank = (
                1 / first_relevant_rank
            )

        else:

            reciprocal_rank = 0


        # ----------------------------------------------------
        # STORE QUERY RESULTS
        # ----------------------------------------------------

        precision_scores.append(
            precision
        )

        recall_scores.append(
            recall
        )

        hit_scores.append(
            hit
        )

        reciprocal_rank_scores.append(
            reciprocal_rank
        )


        # ----------------------------------------------------
        # DISPLAY QUERY METRICS
        # ----------------------------------------------------

        print("\nQuery-Level Metrics:")

        print(
            f"  Precision@{k}: "
            f"{precision:.3f}"
        )

        print(
            f"  Recall@{k}:    "
            f"{recall:.3f}"
        )

        print(
            f"  Hit@{k}:       "
            f"{hit}"
        )

        print(
            f"  Reciprocal Rank: "
            f"{reciprocal_rank:.3f}"
        )


    # ========================================================
    # 6. CALCULATE AGGREGATE METRICS
    # ========================================================

    number_of_queries = len(
        test_cases
    )


    mean_precision = (
        sum(precision_scores)
        /
        number_of_queries
    )


    mean_recall = (
        sum(recall_scores)
        /
        number_of_queries
    )


    hit_rate = (
        sum(hit_scores)
        /
        number_of_queries
    )


    mrr = (
        sum(reciprocal_rank_scores)
        /
        number_of_queries
    )


    # ========================================================
    # DISPLAY AGGREGATE RESULTS
    # ========================================================

    print("\n")
    print("=" * 78)

    print(
        f"FINAL AGGREGATE METRICS @ K = {k}"
    )

    print("=" * 78)

    print(
        f"Mean Precision@{k}: "
        f"{mean_precision:.3f}"
    )

    print(
        f"Mean Recall@{k}:    "
        f"{mean_recall:.3f}"
    )

    print(
        f"Hit Rate@{k}:       "
        f"{hit_rate:.3f}"
    )

    print(
        f"MRR:                 "
        f"{mrr:.3f}"
    )


    return {

        "precision":
            mean_precision,

        "recall":
            mean_recall,

        "hit_rate":
            hit_rate,

        "mrr":
            mrr

    }


# ============================================================
# 7. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    final_results = {}


    # --------------------------------------------------------
    # Evaluate multiple retrieval depths
    # --------------------------------------------------------

    for k in [1, 3, 5, 6]:

        final_results[k] = evaluate_at_k(
            k
        )


    # ========================================================
    # 8. FINAL COMPARISON TABLE
    # ========================================================

    print("\n\n")

    print("=" * 82)

    print(
        "PORTGENIE / PORTNAV AI "
        "- FINAL RAG RETRIEVAL EVALUATION"
    )

    print("=" * 82)


    print(
        f"{'K':<8}"
        f"{'Precision@K':<18}"
        f"{'Recall@K':<18}"
        f"{'Hit Rate@K':<18}"
        f"{'MRR':<12}"
    )


    print("-" * 82)


    for k, result in final_results.items():

        print(
            f"{k:<8}"
            f"{result['precision']:<18.3f}"
            f"{result['recall']:<18.3f}"
            f"{result['hit_rate']:<18.3f}"
            f"{result['mrr']:<12.3f}"
        )


    print("=" * 82)


    # ========================================================
    # 9. IDENTIFY BEST K
    #
    # Selection strategy:
    #   1. Highest Recall
    #   2. Highest Precision
    #   3. Highest MRR
    #   4. Prefer smaller K if otherwise equal
    # ========================================================

    best_k = max(

        final_results,

        key=lambda k: (

            final_results[k]["recall"],

            final_results[k]["precision"],

            final_results[k]["mrr"],

            -k
        )
    )


    best = final_results[
        best_k
    ]


    print("\nRecommended Retrieval Depth:")

    print(
        f"  K = {best_k}"
    )


    print("\nMetrics at Recommended K:")

    print(
        f"  Precision@{best_k}: "
        f"{best['precision']:.3f}"
    )

    print(
        f"  Recall@{best_k}:    "
        f"{best['recall']:.3f}"
    )

    print(
        f"  Hit Rate@{best_k}:  "
        f"{best['hit_rate']:.3f}"
    )

    print(
        f"  MRR:                 "
        f"{best['mrr']:.3f}"
    )


    print("\n" + "=" * 82)

    print(
        "Evaluation completed successfully."
    )

    print("=" * 82)