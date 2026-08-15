import sys
print(">>> APP.PY FILE VERSION: 2026-06-30-v7-retrieval-translate <<<", file=sys.stderr, flush=True)
print(">>> If you do not see this line first, a different app.py is running <<<", file=sys.stderr, flush=True)

import base64
import os

# ==============================
# HuggingFace Offline Settings
# ==============================
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import logging
import warnings
import time
import re
# import logging  # Added for workflow logging
import secrets
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, session, redirect, url_for
from flask_session import Session

warnings.filterwarnings("ignore", message=".*langchain-community.*being sunset.*")

print(">>> Importing langchain_ollama...", file=sys.stderr, flush=True)
from langchain_ollama import OllamaLLM
print(">>> Done importing langchain_ollama.", file=sys.stderr, flush=True)

print(">>> Importing langchain_community.vectorstores (FAISS)...", file=sys.stderr, flush=True)
from langchain_community.vectorstores import FAISS
print(">>> Done importing langchain_community.vectorstores.", file=sys.stderr, flush=True)

print(">>> Importing langchain_huggingface (this one is usually slow)...", file=sys.stderr, flush=True)
from langchain_huggingface import HuggingFaceEmbeddings
print(">>> Done importing langchain_huggingface.", file=sys.stderr, flush=True)

try:
    print(">>> Importing langchain_groq...", file=sys.stderr, flush=True)
    from langchain_groq import ChatGroq
    print(">>> Done importing langchain_groq.", file=sys.stderr, flush=True)
except ImportError:
    print(">>> langchain_groq not installed (ImportError) — continuing without it.", file=sys.stderr, flush=True)
    ChatGroq = None

logging.basicConfig(
    filename='app_workflow.log',
    level=logging.INFO,
    format='%(asctime)s - [%(levelname)s] - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

app = Flask(__name__)
app.secret_key = os.environ.get("FLASK_SECRET_KEY")
if not app.secret_key:
    # Generates a random ephemeral key for this run only, so the app
    # still works for local testing without extra setup -- but this
    # means every restart invalidates all existing sessions (everyone
    # gets logged out). Set FLASK_SECRET_KEY in your environment for
    # a stable key across restarts, which is required for any real
    # deployment (a hardcoded key checked into source control is a
    # real security risk -- anyone with the code could forge sessions).
    app.secret_key = secrets.token_hex(32)
    print(
        ">>> WARNING: FLASK_SECRET_KEY not set in environment. Using a "
        "random ephemeral key for this run -- all sessions will be "
        "invalidated on restart. Set FLASK_SECRET_KEY for production.",
        file=sys.stderr, flush=True
    )

# =====================================================
# SERVER-SIDE SESSION STORAGE
# =====================================================
# By default, Flask stores the ENTIRE session (including the growing
# chat message history) inside the browser cookie itself, signed but
# not encrypted. Cookies are capped at ~4KB by browsers — once a chat
# has a few exchanges, the cookie exceeds that limit and browsers may
# silently drop it, causing chat history to mysteriously stop
# persisting. Flask-Session instead stores the actual session data in
# files on the server and only keeps a small session ID in the
# cookie, so this limit is no longer a concern.
app.config['SESSION_TYPE'] = 'filesystem'
app.config['SESSION_FILE_DIR'] = os.path.join(os.getcwd(), 'flask_session_data')
app.config['SESSION_PERMANENT'] = False
Session(app)

import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash

# =====================================================
# REAL USER DATABASE (SQLite)
# =====================================================
# Accounts created through the /register endpoint (the actual User
# Registration form) are persisted here and survive Flask restarts.
# Passwords are hashed with werkzeug's generate_password_hash — never
# stored in plaintext.
DB_PATH = os.path.join(os.getcwd(), "users.db")

# A couple of demo accounts are still seeded on first run, so login
# keeps working immediately without needing to register first.
DEMO_ACCOUNTS = [
    {"username": "admin", "password": "admin123", "display_name": "Port Admin"},
    {"username": "priya", "password": "priya123", "display_name": "Priya Sharma"},
]

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MOBILE_REGEX = re.compile(r"^\d{10}$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_]{3,30}$")

def is_valid_email(value):
    return bool(value) and bool(EMAIL_REGEX.match(value.strip()))

def is_valid_mobile(value):
    return bool(value) and bool(MOBILE_REGEX.match(value.strip()))

def is_valid_username(value):
    return bool(value) and bool(USERNAME_REGEX.match(value.strip()))

def generate_reference_id(prefix, include_time=False):
    """
    Generates a sortable reference ID combining a date (and optionally
    time) component with a short random suffix for uniqueness, e.g.
    REG-20260722-A1B2 or TXN-20260722143512-A1B2.

    Sorting these IDs as plain strings now matches chronological
    creation order, which the earlier random-only schemes (e.g. plain
    REG-XXXXXXXX hex) did not support -- useful for admin views, log
    review, or just eyeballing "which came first" without a separate
    timestamp column.
    """
    stamp = datetime.now().strftime("%Y%m%d%H%M%S" if include_time else "%Y%m%d")
    suffix = secrets.token_hex(2).upper()  # 4 hex chars, keeps IDs short
    return f"{prefix}-{stamp}-{suffix}"

def get_db_connection():
    # timeout=10 makes SQLite retry for up to 10 seconds instead of
    # failing instantly with "database is locked" on brief contention
    # (e.g. two requests writing at nearly the same moment, or a file
    # sync tool like OneDrive briefly touching the file).
    #
    # NOTE: deliberately NOT using WAL mode here. WAL relies on a
    # shared-memory-mapped .shm file for coordination between
    # connections, and that mechanism is known to be unreliable on
    # OneDrive-synced folders (a very common location for
    # C:\Users\<name>\... paths on Windows) -- OneDrive's background
    # syncing can interfere with that locking and make "database is
    # locked" errors WORSE, not better. The default rollback-journal
    # mode plus a generous timeout is more robust in that environment,
    # even though WAL is usually the recommended fix in general.
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    return conn

def init_user_db():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            display_name TEXT NOT NULL,
            user_type TEXT,
            entity_name TEXT,
            entity_email TEXT,
            entity_mobile TEXT,
            reference_number TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()

    existing_count = conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()["c"]
    if existing_count == 0:
        for account in DEMO_ACCOUNTS:
            conn.execute(
                "INSERT INTO users (username, password_hash, display_name, created_at) "
                "VALUES (?, ?, ?, ?)",
                (
                    account["username"],
                    generate_password_hash(account["password"]),
                    account["display_name"],
                    datetime.now().isoformat(),
                ),
            )
        conn.commit()
        logging.info(f"Seeded {len(DEMO_ACCOUNTS)} demo account(s) into users.db")

    conn.close()

def find_user_by_username(username):
    conn = get_db_connection()
    row = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    conn.close()
    return row

def create_user(username, password, display_name, extra_fields=None):
    """
    Returns (success: bool, message_or_reference: str).
    On success, message_or_reference is the generated reference number.
    On failure, it's a human-readable error message.
    """
    extra_fields = extra_fields or {}
    if find_user_by_username(username) is not None:
        return False, "That username is already taken. Please choose another."

    reference_number = generate_reference_id("REG")
    conn = get_db_connection()
    try:
        conn.execute(
            """
            INSERT INTO users (
                username, password_hash, display_name, user_type,
                entity_name, entity_email, entity_mobile,
                reference_number, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username,
                generate_password_hash(password),
                display_name,
                extra_fields.get("user_type", ""),
                extra_fields.get("entity_name", ""),
                extra_fields.get("entity_email", ""),
                extra_fields.get("entity_mobile", ""),
                reference_number,
                datetime.now().isoformat(),
            ),
        )
        conn.commit()
        return True, reference_number
    except sqlite3.IntegrityError:
        return False, "That username is already taken. Please choose another."
    finally:
        conn.close()

init_user_db()
# =====================================================
# ONE-TIME ADMIN ACCOUNT CREATION
# =====================================================

admin_username = "Priyadarshini_admin"

if find_user_by_username(admin_username) is None:
    admin_password = input("Create password for Priyadarshini_admin: ")

    success, result = create_user(
        username=admin_username,
        password=admin_password,
        display_name="Priyadarshini - Administrator",
        extra_fields={
            "user_type": "Administrator",
            "entity_name": "Chennai Port Authority"
        }
    )

    if success:
        print("Admin account created successfully.")
        print("Admin Username:", admin_username)
    else:
        print("Admin account creation failed:", result)

def init_complaints_db():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS complaints (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ticket_number TEXT UNIQUE NOT NULL,
            transaction_id TEXT NOT NULL,
            application_ref TEXT,
            issue_type TEXT NOT NULL,
            transaction_timestamp TEXT NOT NULL,
            complaint_details TEXT NOT NULL,
            username TEXT,
            status TEXT NOT NULL DEFAULT 'Open',
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def get_open_complaint_for_transaction(transaction_id):
    """
    Business rule: don't allow a second complaint to be filed against a
    transaction that already has an open (unresolved) complaint --
    prevents accidental duplicate submissions (e.g. double-clicking
    Submit) and ticket spam for the same underlying issue. A NEW
    complaint is still allowed once the earlier one is no longer
    'Open' (e.g. marked Resolved/Closed by support staff), since that
    likely represents a genuinely new issue.
    Returns the existing ticket_number if a matching open complaint
    exists, otherwise None.
    """
    conn = get_db_connection()
    row = conn.execute(
        "SELECT ticket_number FROM complaints WHERE transaction_id = ? AND status = 'Open' LIMIT 1",
        (transaction_id,)
    ).fetchone()
    conn.close()
    return row["ticket_number"] if row else None

ISSUE_LABELS = {
    "payment_failed": "Payment Deducted but Status Failed",
    "double_charged": "Double Amount Charged",
    "receipt_missing": "Receipt Generation Failure",
    "gateway_timeout": "Gateway Session Timeout Error",
    "other": "Other Account/Billing Issues",
}

def get_issue_label(issue_type):
    """Falls back to a title-cased version of the raw value for any
    future issue_type that isn't in the map yet, instead of showing
    nothing or crashing."""
    return ISSUE_LABELS.get(issue_type, issue_type.replace("_", " ").title())

# (background, text) color pairs. Only "Open" is reachable today --
# there's no admin interface yet to move a complaint into any of the
# other states -- but the mapping is ready for when that exists.
STATUS_COLORS = {
    "Open": ("#fef9c3", "#a16207"),
    "Under Review": ("#dbeafe", "#1d4ed8"),
    "In Progress": ("#fed7aa", "#c2410c"),
    "Resolved": ("#dcfce7", "#15803d"),
    "Rejected": ("#fee2e2", "#b91c1c"),
    "Closed": ("#e2e8f0", "#475569"),
}

def get_status_colors(status):
    return STATUS_COLORS.get(status, ("#e2e8f0", "#475569"))

# --- Enterprise-portal-style display fields ---
# NOTE: department and priority are derived heuristically from
# issue_type for display purposes -- there is no real routing/triage
# system behind these yet. Same for STATUS_MESSAGES below: only "Open"
# is reachable today since there's no admin interface to move a
# complaint through the other states.

ISSUE_TO_DEPARTMENT = {
    "payment_failed": "Digital Support Desk",
    "double_charged": "Digital Support Desk",
    "receipt_missing": "Billing & Accounts Team",
    "gateway_timeout": "Digital Support Desk",
    "other": "Port Operations Helpdesk",
}

ISSUE_TO_PRIORITY = {
    "payment_failed": "High",
    "double_charged": "High",
    "receipt_missing": "Medium",
    "gateway_timeout": "Medium",
    "other": "Low",
}

STATUS_MESSAGES = {
    "Open": "Your complaint has been registered successfully. Our support team will review it shortly.",
    "Under Review": "Your complaint is being reviewed by our support team.",
    "In Progress": "Our team is actively working on resolving your complaint.",
    "Resolved": "This complaint has been resolved. Contact support if the issue persists.",
    "Rejected": "This complaint was reviewed and could not be processed. Contact support for details.",
    "Closed": "This complaint has been closed.",
}

def get_department_for_issue(issue_type):
    return ISSUE_TO_DEPARTMENT.get(issue_type, "Port Operations Helpdesk")

def get_priority_for_issue(issue_type):
    return ISSUE_TO_PRIORITY.get(issue_type, "Medium")

def get_status_message(status):
    return STATUS_MESSAGES.get(status, "Your complaint is being processed.")

def add_business_days(start_date, days):
    """Adds N business days (Mon-Fri) to a date, skipping weekends."""
    current = start_date
    added = 0
    while added < days:
        current += timedelta(days=1)
        if current.weekday() < 5:  # 0=Monday ... 4=Friday
            added += 1
    return current

def get_expected_resolution_date(created_at_dt, business_days=2):
    """Returns a formatted target resolution date, e.g. '24 Jul 2026'."""
    target = add_business_days(created_at_dt, business_days)
    return target.strftime("%d %b %Y")

def get_complaints_for_user(username):
    """Returns all complaints filed by this username, most recent first."""
    if not username:
        return []
    conn = get_db_connection()
    rows = conn.execute(
        "SELECT * FROM complaints WHERE username = ? ORDER BY id DESC",
        (username,)
    ).fetchall()
    conn.close()
    return rows

def create_complaint(transaction_id, application_ref, issue_type,
                      transaction_timestamp, complaint_details, username):
    """Returns the generated ticket_number on success."""
    ticket_number = generate_reference_id("CMP")
    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO complaints (
            ticket_number, transaction_id, application_ref, issue_type,
            transaction_timestamp, complaint_details, username,
            status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ticket_number,
            transaction_id,
            application_ref,
            issue_type,
            transaction_timestamp,
            complaint_details,
            username,
            "Open",
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return ticket_number

init_complaints_db()

def init_applications_db():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS applications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            application_id TEXT UNIQUE NOT NULL,
            transaction_id TEXT UNIQUE NOT NULL,
            username TEXT,
            application_type TEXT NOT NULL,
            contact TEXT,
            details TEXT,
            status TEXT NOT NULL DEFAULT 'Approved',
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def create_application(application_type, contact, details, username):
    """
    Simulates the full 'Application Submitted -> Payment Successful'
    flow in one step (no real payment gateway exists in this demo), so
    both IDs are generated together and the application is immediately
    marked Approved. Returns (application_id, transaction_id).
    """
    application_id = generate_reference_id("APACS")
    transaction_id = generate_reference_id("TXN", include_time=True)

    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO applications (
            application_id, transaction_id, username, application_type,
            contact, details, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            application_id,
            transaction_id,
            username,
            application_type,
            contact,
            details,
            "Approved",
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return application_id, transaction_id

def get_latest_transaction_for_user(username):
    """Returns the most recent application row for this username, or None."""
    if not username:
        return None
    conn = get_db_connection()
    row = conn.execute(
        "SELECT * FROM applications WHERE username = ? ORDER BY id DESC LIMIT 1",
        (username,)
    ).fetchone()
    conn.close()
    return row
def get_transaction_by_id(transaction_id, username=None):
    """
    Returns the application row for a specific transaction ID.
    If username is supplied, only that user's transaction is returned.
    """
    if not transaction_id:
        return None

    conn = get_db_connection()

    if username:
        row = conn.execute(
            """
            SELECT *
            FROM applications
            WHERE transaction_id = ?
              AND username = ?
            LIMIT 1
            """,
            (transaction_id, username)
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT *
            FROM applications
            WHERE transaction_id = ?
            LIMIT 1
            """,
            (transaction_id,)
        ).fetchone()

    conn.close()
    return row   
def get_transaction_status_response(transaction_id, language="english"):
    """
    Returns a chatbot response for a specific transaction ID.
    The transaction is restricted to the currently logged-in user.
    """
    username = session.get("username", "")

    row = get_transaction_by_id(
        transaction_id=transaction_id,
        username=username
    )

    if row is None:
        if language.lower() == "hindi":
            return (
                "🔎 <b>लेनदेन नहीं मिला</b><br><br>"
                f"लेनदेन संदर्भ संख्या: <b>{transaction_id}</b><br><br>"
                "यह लेनदेन आपके खाते में नहीं मिला। "
                "कृपया Transaction Reference ID जांचकर पुनः प्रयास करें।"
            )

        return (
            "🔎 <b>Transaction Not Found</b><br><br>"
            f"Transaction Reference ID: <b>{transaction_id}</b><br><br>"
            "We could not find this transaction for your account. "
            "Please verify the Transaction Reference ID and try again."
        )

    status = row["status"]
    application_id = row["application_id"]
    application_type = row["application_type"]
    created_at = row["created_at"]

    if language.lower() == "hindi":
        return (
            "🛂 <b>लेनदेन स्थिति</b><br><br>"
            f"• <b>लेनदेन संदर्भ:</b> {transaction_id}<br>"
            f"• <b>आवेदन आईडी:</b> {application_id}<br>"
            f"• <b>पास प्रकार:</b> {application_type}<br>"
            f"• <b>स्थिति:</b> 🟢 {status}<br>"
            f"• <b>जमा करने की तारीख:</b> {created_at}<br><br>"
            f"आपका <b>{application_type}</b> आवेदन "
            f"<b>{status}</b> है।"
        )

    return (
        "🛂 <b>Transaction Status</b><br><br>"
        f"• <b>Transaction Reference:</b> {transaction_id}<br>"
        f"• <b>Application ID:</b> {application_id}<br>"
        f"• <b>Pass Type:</b> {application_type}<br>"
        f"• <b>Status:</b> 🟢 {status}<br>"
        f"• <b>Submitted On:</b> {created_at}<br><br>"
        f"Your <b>{application_type}</b> application "
        f"has been <b>{status}</b>."
    )    

def get_application_count_for_user(username):
    """Returns the total number of applications this user has submitted."""
    if not username:
        return 0
    conn = get_db_connection()
    count = conn.execute(
        "SELECT COUNT(*) AS c FROM applications WHERE username = ?", (username,)
    ).fetchone()["c"]
    conn.close()
    return count

init_applications_db()

def init_contact_messages_db():
    conn = get_db_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS contact_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            reference_number TEXT UNIQUE NOT NULL,
            full_name TEXT NOT NULL,
            email TEXT NOT NULL,
            category TEXT NOT NULL,
            message TEXT NOT NULL,
            username TEXT,
            created_at TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()

def create_contact_message(full_name, email, category, message, username):
    """Returns the generated reference_number on success."""
    reference_number = generate_reference_id("CONTACT")
    conn = get_db_connection()
    conn.execute(
        """
        INSERT INTO contact_messages (
            reference_number, full_name, email, category, message,
            username, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            reference_number,
            full_name,
            email,
            category,
            message,
            username,
            datetime.now().isoformat(),
        ),
    )
    conn.commit()
    conn.close()
    return reference_number

init_contact_messages_db()

def matches_keyword(user_text, keywords):
    for kw in keywords:
        pattern = r"\b" + re.escape(kw) + r"\b"
        if re.search(pattern, user_text):
            return True
    return False

def img_to_base64(path):
    try:
        with open(path, "rb") as img:
            return base64.b64encode(img.read()).decode()
    except Exception as e:
        logging.warning(f"Failed to load image asset at {path}: {str(e)}")
        return ""

print(">>> Loading background/avatar image assets...", file=sys.stderr, flush=True)
BACKGROUND_IMG = img_to_base64("assets/Backimg.jpg")
PASS_STATUS_BG = img_to_base64("assets/pass_status_image.jpg")
print(">>> Done loading image assets.", file=sys.stderr, flush=True)

# Taking the captain photo from asset.
AVATAR_URL = "data:image/png;base64," + img_to_base64("assets/captain_priyachi.png")

LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")
GROQ_MODEL   = os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")
HF_HUB_OFFLINE_FLAG = os.environ.get("HF_HUB_OFFLINE", "0")

print(f">>> ENV CHECK: LLM_PROVIDER = '{LLM_PROVIDER}'", file=sys.stderr, flush=True)
print(f">>> ENV CHECK: GROQ_API_KEY length = {len(GROQ_API_KEY)} chars (0 means not set)", file=sys.stderr, flush=True)
print(f">>> ENV CHECK: GROQ_MODEL = '{GROQ_MODEL}'", file=sys.stderr, flush=True)
print(f">>> ENV CHECK: HF_HUB_OFFLINE = '{HF_HUB_OFFLINE_FLAG}'", file=sys.stderr, flush=True)

try:
    logging.info(f"Initializing AI Components (Embeddings, FAISS DB, LLM provider={LLM_PROVIDER})...")
    print(">>> Creating HuggingFaceEmbeddings object (loads the embedding model into memory)...", file=sys.stderr, flush=True)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    print(">>> HuggingFaceEmbeddings created successfully.", file=sys.stderr, flush=True)

    print(">>> Loading FAISS vector store from disk ('vector_store/')...", file=sys.stderr, flush=True)
    db = FAISS.load_local("vector_store", embeddings, allow_dangerous_deserialization=True)
    print(">>> FAISS vector store loaded successfully.", file=sys.stderr, flush=True)

    if LLM_PROVIDER == "groq":
        if ChatGroq is None:
            raise RuntimeError("langchain-groq is not installed. Run: pip install langchain-groq")
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY environment variable is not set. Get a free key at https://console.groq.com")
        print(">>> Creating ChatGroq client...", file=sys.stderr, flush=True)
        llm = ChatGroq(model=GROQ_MODEL, api_key=GROQ_API_KEY, temperature=0.3)
        print(">>> ChatGroq client created.", file=sys.stderr, flush=True)
        logging.info(f"Using Groq cloud LLM: {GROQ_MODEL}")
    else:
        print(">>> Creating OllamaLLM client (requires local Ollama server running)...", file=sys.stderr, flush=True)
        llm = OllamaLLM(model=OLLAMA_MODEL)
        print(">>> OllamaLLM client created.", file=sys.stderr, flush=True)
        logging.info(f"Using local Ollama LLM: {OLLAMA_MODEL}")

    rag_ready = True
    print(">>> AI Components fully initialized. rag_ready = True", file=sys.stderr, flush=True)
    logging.info("AI Components successfully loaded and ready for queries.")
except Exception as e:
    print(f">>> AI COMPONENT INIT FAILED: {e}", file=sys.stderr, flush=True)
    logging.error(f"Error loading AI Components: {str(e)}")
    db = None
    llm = None
    rag_ready = False

def translate_query_to_english(text, llm):
    """
    Translates a Hindi (or Romanized Hindi/Hinglish) query into English
    before running FAISS similarity search. The vector store's embedding
    model (all-MiniLM-L6-v2) is English-only, so a Hindi-script or
    Hinglish query wouldn't match English manual chunks well without
    this step. If the query is already English, translating it is a
    safe no-op — the model just returns equivalent English text.

    Includes domain context and few-shot examples so common APACS-
    specific Hinglish phrasing (which is often loosely spelled or
    grammatically informal) translates correctly instead of being
    misread — e.g. "paas" in a port-pass context should translate to
    "pass" (the gate pass), not "crossing" (a valid but unrelated
    meaning of the same Hindi word).

    Falls back to the original text if translation fails, so retrieval
    can still attempt a match rather than erroring out.
    """
    try:
        translation_prompt = f"""Translate the following text to English. The text is a question
about APACS, a Chennai Port Authority system for gate passes (Driver
Pass, Vehicle Pass, Person Pass, Seafarer Pass, Cargo Handling
Equipment Pass, Material Movement Pass), registration, documents,
payments, and gate entry.

The input is often informal, Romanized Hindi (Hinglish) with loose or
inconsistent spelling. In this context:
- "paas" / "pass" almost always means a port/gate PASS, not "crossing"
  or any other meaning of the Hindi word "पास".
- "chahiye" / "vahiye" / "vhahie" / "vaahiye" are all misspellings of
  the same word, meaning "is needed" / "is required".
- "ke liye" means "for". "kaise kare" means "how to do".

Examples:
Hinglish: "driver pass ke liye kya chahiye"
English: What is needed for a Driver Pass?

Hinglish: "vehicle pass kaise banaye"
English: How do I create a Vehicle Pass?

Hinglish: "driver paas ke kya vahiye"
English: What is needed for a Driver Pass?

Hinglish: "gadi pass ke liye documents kya hai"
English: What documents are needed for a vehicle pass?

If the input is already in English, repeat it unchanged. Reply with
ONLY the English translation, nothing else — no quotes, no
explanation.

Text: {text}"""
        result = llm.invoke(translation_prompt)
        translated = result.content if hasattr(result, "content") else result
        return translated.strip()
    except Exception as e:
        logging.warning(f"Query translation to English failed, using original text: {e}")
        return text

try:
    from rapidfuzz import fuzz
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False
    logging.warning(
        "rapidfuzz is not installed -- fuzzy keyword matching for typos "
        "is disabled (falls straight to LLM classification instead). "
        "Run: pip install rapidfuzz"
    )

# Keywords that remain valid for EXACT matching but are excluded from
# fuzzy typo-tolerance specifically, because real-world testing found
# they cause false-positive matches against unrelated messages:
#
# - "login" / "log in": both are near-perfect prefixes of "logins"
#   (plural), so any message containing "logins" -- e.g. "can a
#   company have multiple logins?" -- scores 100 and 83.3 respectively
#   on partial_ratio, misrouting a genuine FAQ-style question (with a
#   real, different answer in the manual) to the plain Login response.
# - "register": scores 87.5 against "registration" (e.g. "what happens
#   if my registration is reverted") via the shared "regist-" prefix,
#   incorrectly routing a genuine FAQ question to the plain Register
#   navigational response.
# - "new application": shares the stem "application" with unrelated
#   phrases like "...for pass applications" (plural), scoring just
#   above threshold (82.8) and intercepting questions that have
#   nothing to do with starting a new application (e.g. a question
#   about required photo format).
#
# All three remain in their respective EXACT keyword lists, since
# exact, correctly-spelled matches for these phrases should still
# route instantly -- only the fuzzy/typo-tolerant path is disabled.
FUZZY_EXCLUDED_KEYWORDS = {"login", "log in", "register", "new application"}

def fuzzy_matches_keyword(user_text, keywords, threshold=82):
    """
    Catches typo'd or slightly-misspelled keyword phrases (e.g. "pass
    sstatus" vs "pass status") using cheap fuzzy string similarity
    instead of an LLM call. This sits between exact keyword matching
    and LLM intent classification in the routing order: exact match is
    free and instant, fuzzy match is still near-instant (no network
    call, no model inference) and catches most typos, and the LLM is
    reserved for requests that are worded completely differently from
    any known keyword -- not just misspelled.

    Very short keywords (e.g. "hi", "hey") are skipped here on purpose.
    rapidfuzz's partial_ratio looks for the best-matching SUBSTRING
    anywhere in the input, so a 2-character keyword like "hi" scores a
    perfect 100 the moment those two letters appear consecutively
    ANYWHERE in a longer message -- including by pure coincidence, e.g.
    "hi" hiding inside "achahie" (a Hinglish spelling of "chahiye").
    That caused real questions to get misrouted to the greeting
    response. Exact matching (matches_keyword, word-boundary regex)
    already handles short keywords safely, so skipping them here only
    removes unsafe fuzzy/typo tolerance for words too short to fuzzy-
    match reliably in the first place -- longer keywords in the same
    list (e.g. "hello", "good morning") still get full typo tolerance.

    The mirror-image problem also applies, and is guarded against here
    too: a very short USER MESSAGE (e.g. "hi") can score a perfect or
    near-perfect partial_ratio against a much longer keyword, purely
    because those few characters happen to appear together somewhere
    inside it -- e.g. "hi" scores 100 against the Hinglish keyword
    "kaam nahi kar raha", since "hi" sits inside "nahi" (Hindi for
    "not"). This let a plain "hi" greeting fuzzy-match a "technical
    issue" keyword by coincidence. Skipping fuzzy matching entirely for
    very short messages closes this whole class of bug in one place,
    rather than special-casing individual keywords whenever it recurs.
    """
    if not RAPIDFUZZ_AVAILABLE:
        return False
    MIN_FUZZY_KEYWORD_LENGTH = 4
    MIN_FUZZY_MESSAGE_LENGTH = 4
    if len(user_text) < MIN_FUZZY_MESSAGE_LENGTH:
        return False
    for kw in keywords:
        if len(kw) < MIN_FUZZY_KEYWORD_LENGTH:
            continue
        if kw in FUZZY_EXCLUDED_KEYWORDS:
            continue
        score = fuzz.partial_ratio(kw, user_text)
        if score >= threshold:
            return True
    return False

def classify_intent(user_input, llm):
    """
    Uses the LLM to classify the user's message into one of six routing
    categories, so static responses (registration, login, pass status,
    etc.) still trigger correctly even with typos, informal phrasing,
    or unusual wording that fixed keyword-matching would miss -- e.g.
    "tell ke about pass sstatus" should route to pass_status despite
    the typo and phrasing, but wouldn't match any \\bstatus\\b-style
    keyword pattern.

    Returns one of: "registration", "login", "pass_status", "complaint",
    "application_form", "contact_us", "technical_issue", "greeting", "general"
    -- or None if the LLM call fails or is unavailable, so the caller
    can fall back to the existing keyword-matching logic rather than
    erroring out. This matters because the static responses currently
    work even when the LLM is completely unreachable (pure regex, no
    LLM call needed) -- classification must not take that resilience
    away, only add accuracy on top of it when the LLM is available.
    """
    if llm is None:
        return None

    intent_prompt = f"""Classify the user's message below into EXACTLY ONE of these categories.
Reply with ONLY the category label, nothing else -- no explanation, no punctuation.

Categories:
- registration: asking how to register, sign up, or create a company/user account on APACS
- login: asking about the login page, portal URL, or how to sign in
- pass_status: asking to check the status of a pass or registration application
- complaint: asking about filing a complaint, a payment/transaction issue, or a dispute
- application_form: asking how to apply for a new pass or fill an application form
- contact_us: asking for a phone number, email, helpline, or how to reach human support
- technical_issue: reporting that the website, app, or a page isn't working, is down, crashed, or won't load
- greeting: a simple greeting like hi, hello, hey, good morning
- general: any other question about APACS (pass types, documents, fees, gate entry, blacklisting, etc.) or anything unclear

The message may contain typos, informal language, or unusual phrasing
(including Hinglish or shorthand). Classify based on INTENT, not exact
wording.

Examples:
Message: "tell ke about pass sstatus"
Category: pass_status

Message: "hw do i sign up my company"
Category: registration

Message: "wheres the login page"
Category: login

Message: "my payment got deducted twice, wat do i do"
Category: complaint

Message: "how to apply for driver pass"
Category: application_form

Message: "whats ur helpline number"
Category: contact_us

Message: "website kaam nahi kar raha hai"
Category: technical_issue

Message: "yo"
Category: greeting

Message: "what documents do i need for a vehicle pass"
Category: general

Message: {user_input}
Category:"""

    try:
        result = llm.invoke(intent_prompt)
        raw = result.content if hasattr(result, "content") else result
        label = raw.strip().lower()

        valid_labels = {
            "registration", "login", "pass_status", "complaint",
            "application_form", "contact_us", "technical_issue", "greeting", "general"
        }
        for valid in valid_labels:
            if valid in label:
                return valid

        logging.warning(f"Intent classification returned an unrecognized label: '{label}'. Falling back to keyword matching.")
        return None
    except Exception as e:
        logging.warning(f"Intent classification failed, falling back to keyword matching: {e}")
        return None

def generate_response(user_input, language="english"):
    user_text = user_input.lower().strip()
    search_query = user_input
    is_hindi = language.lower() == "hindi"

    logging.info(
        f"Processing query pipeline for: '{user_input}' "
        f"(language='{language}')"
    )

    # =====================================================
    # TRANSACTION STATUS DETECTION
    # =====================================================
    # Detect TXN reference IDs anywhere in the user's message.
    # This also handles messages such as:
    # "I want to know the statusTXN-20260810200609-ED82"
    # where there is no space before the TXN ID.
    # =====================================================

    transaction_match = re.search(
        r"TXN-\d{14}-[A-Z0-9]{4}",
        user_input,
        re.IGNORECASE
    )

    if transaction_match:
        transaction_id = transaction_match.group(0).upper()

        logging.info(
            f"Transaction Status lookup detected: {transaction_id}"
        )

        return get_transaction_status_response(
            transaction_id,
            language
        )
            # =====================================================
    # UNSUPPORTED VVIP PASS HANDLING
    # =====================================================
    # VVIP Pass is not one of the supported PortGENIE pass
    # types. Intercept it before RAG/LLM so the assistant
    # does not invent a VVIP application process.
    # =====================================================

    if re.search(r"\bvvip\b", user_text, re.IGNORECASE) or "वीवीआईपी" in user_text:
        logging.info(
            "Unsupported VVIP Pass query detected — "
            "returning grounded limitation response."
        )

        if is_hindi:
            return (
                "⚠️ <b>वीवीआईपी पास</b><br><br>"
                "वीवीआईपी पास वर्तमान में PortGENIE में उपलब्ध "
                "समर्थित पास प्रकारों में शामिल नहीं है।<br><br>"
                "कृपया आवेदन फॉर्म में उपलब्ध पास प्रकारों में से "
                "उपयुक्त पास प्रकार चुनें।"
            )

        return (
            "⚠️ <b>VVIP Pass</b><br><br>"
            "VVIP Pass is not currently available among the "
            "supported pass types in PortGENIE.<br><br>"
            "Please select an available pass type from the "
            "Application Form."
        )

    registration_keywords = [
        "register", "new user", "sign up", "signup",
        "create account", "new registration", "user registration",
        "how to register", "apply for registration"
    ]
    login_keywords = [
        "login", "log in", "login page", "sign in", "signin",
        "apacs portal", "gatepass", "gate pass portal"
    ]
    pass_status_keywords = [
        "pass status", "check my pass", "track my pass", "track status",
        "check status", "pass tracking", "track pass", "track my application",
        "check my registration status", "registration status"
    ]
    complaint_keywords = [
        "complaint", "complain", "file a complaint", "transaction complaints",
        "payment issue", "wallet issue", "dispute", "report an issue",
        "raise a complaint", "raise a ticket"
    ]
    application_form_keywords = [
    "application form",
    "open application form",
    "open the application form",
    "go to application form",
    "go to the application form",
    "show application form",
    "show me the application form",
    "take me to application form",
    "take me to the application form",
    "application form page"
]
    contact_us_keywords = [
        "contact us", "contact support", "customer support", "helpline",
        "support number", "phone number", "support email", "contact number",
        "talk to someone", "reach support", "contact details", "helpdesk"
    ]
    technical_issue_keywords = [
        "website not working", "site not working", "website down", "site down",
        "website is down", "site is down", "page not loading", "not loading",
        "app not working", "app crashed", "website crashed", "not opening",
        "technical issue", "technical problem", "not working",
        "kaam nahi kar raha", "chal nahi raha"
    ]
    greetings = ["hi", "hello", "hey", "good morning", "good afternoon", "good evening"]

    # =====================================================
    # ROUTING DECISION -- cheapest method first, LLM last.
    #
    # Step 1: exact keyword matching (free, instant, no LLM call).
    # Step 2: fuzzy keyword matching via rapidfuzz (still free/instant,
    #         catches typos like "pass sstatus" without an LLM call).
    # Step 3: LLM intent classification -- only reached if steps 1-2
    #         found nothing, i.e. the request doesn't resemble any
    #         known keyword phrase at all (differently-worded, not
    #         just misspelled). This means common navigational
    #         requests (login, registration, pass status, complaint,
    #         application form, greetings) -- including typo'd ones --
    #         cost ZERO LLM calls. Only genuinely ambiguous or
    #         general-knowledge questions pay for classification, and
    #         those were always going to need an LLM call for RAG
    #         answer generation anyway.
    # =====================================================
    intent = None
    match_method = "none"

    if matches_keyword(user_text, registration_keywords):
        intent = "registration"
    elif matches_keyword(user_text, login_keywords):
        intent = "login"
    elif matches_keyword(user_text, pass_status_keywords):
        intent = "pass_status"
    elif matches_keyword(user_text, complaint_keywords):
        intent = "complaint"
    elif matches_keyword(user_text, application_form_keywords):
        intent = "application_form"
    elif matches_keyword(user_text, contact_us_keywords):
        intent = "contact_us"
    elif matches_keyword(user_text, technical_issue_keywords):
        intent = "technical_issue"
    elif user_text in greetings:
        intent = "greeting"

    if intent:
        match_method = "exact keyword"

    if intent is None:
        if fuzzy_matches_keyword(user_text, registration_keywords):
            intent = "registration"
        elif fuzzy_matches_keyword(user_text, login_keywords):
            intent = "login"
         # DO NOT fuzzy-match pass status.
         # Otherwise questions such as:
        # "How do I receive my pass?"
        # may incorrectly go to Pass Status.
         #
        # elif fuzzy_matches_keyword(user_text, pass_status_keywords):
    # 
        elif fuzzy_matches_keyword(user_text, complaint_keywords):
            intent = "complaint"
        elif fuzzy_matches_keyword(user_text, contact_us_keywords):
            intent = "contact_us"
        elif fuzzy_matches_keyword(user_text, technical_issue_keywords):
            intent = "technical_issue"
        elif fuzzy_matches_keyword(user_text, greetings):
            intent = "greeting"

        if intent:
            match_method = "fuzzy keyword"

    if intent is None:
        search_query = user_input

        if is_hindi:
            logging.info("Language is Hindi — translating query to English before intent routing...")
            search_query = translate_query_to_english(user_input, llm)
            logging.info(f"Translated search query: '{search_query}'")

        document_signal_keywords = [
            "driver pass", "vehicle pass", "person pass", "seafarer",
            "cargo", "material movement", "documents", "required",
            "vendor pass", "vvip pass",
            "qr code", "qr scanner", "qr not scanning",
            "scanner cannot read", "scan my pass", "pass at the gate",
            "number plate", "gate staff", "manual verification",
            "what steps", "what are the steps", "steps should i follow",
            "how do i apply", "how to apply", "how can i apply",
            "how can i get", "how do i get",
            "procedure", "process", "requirements",
            "active pass", "another pass", "second pass",
            "eligible", "eligibility",
            # Pass delivery / receipt questions -> RAG
            "receive my pass", "receive pass",
            "get my pass", "pass delivery",
            "digital pass", "download my pass",
            "pass sent", "email my pass"
        ]

        if matches_keyword(search_query.lower(), document_signal_keywords):
            match_method = "document-signal keyword (classify_intent skipped)"
        else:
            intent = classify_intent(search_query, llm)
            match_method = "LLM classification" if intent else "none (LLM unavailable)"

    logging.info(f"Routing decision: intent={intent or 'general/unmatched'}, method={match_method}")

    if intent == "registration":
        logging.info("Workflow Match: Registration rule triggered — showing info + link, no auto-redirect.")
        if is_hindi:
            return (
                "📝 <b>उपयोगकर्ता पंजीकरण</b><br><br>"
                "APACS पर पंजीकरण करने के लिए, आपको अपना उपयोगकर्ता प्रकार चुनना होगा, "
                "संगठन/पहचान विवरण देना होगा, और आवश्यक दस्तावेज़ (जैसे GST, PAN, "
                "और हस्ताक्षरित अनुरोध पत्र) अपलोड करने होंगे। सबमिट करने के बाद, "
                "आपका आवेदन सक्षम प्राधिकारी की मंजूरी के लिए भेजा जाता है, और लॉगिन "
                "क्रेडेंशियल्स आपको ईमेल किए जाते हैं।<br><br>"
                "<a href='/user_registration' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "उपयोगकर्ता पंजीकरण पृष्ठ पर जाएं</a>"
            )
        return (
            "📝 <b>User Registration</b><br><br>"
            "To register on APACS, you'll need to select your User Type, "
            "provide organization/identity details, and upload the required "
            "documents (such as GST, PAN, and a signed Requisition Letter). "
            "Once submitted, your application goes to the competent authority "
            "for approval, and login credentials are emailed to you.<br><br>"
            "<a href='/user_registration' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the User Registration page</a>"
        )

    if intent == "login":
        logging.info("Workflow Match: Login rule triggered.")
        if is_hindi:
            return """
🔐 <b>APACS पोर्टल लॉगिन</b><br><br>
🌐 <a href="https://gatepass.chennaiport.gov.in/" target="_blank" style="color:#113388; text-decoration:underline; font-weight:600; cursor:pointer;">
https://gatepass.chennaiport.gov.in/
</a><br><br>
आप इस पोर्टल का उपयोग कर सकते हैं:<br>
* ड्राइवर पास<br>
* वाहन पास<br>
* विज़िटर पास
"""
        return """
🔐 <b>APACS Portal Login</b><br><br>
🌐 <a href="https://gatepass.chennaiport.gov.in/" target="_blank" style="color:#113388; text-decoration:underline; font-weight:600; cursor:pointer;">
https://gatepass.chennaiport.gov.in/
</a><br><br>
You can use this portal for:<br>
* Driver Pass<br>
* Vehicle Pass<br>
* Visitor Pass
"""

    if intent == "pass_status":
        logging.info("Workflow Match: Pass Status rule triggered — showing info + link.")
        if is_hindi:
            return (
                "🛂 <b>पास स्टेटस</b><br><br>"
                "आप अपने पास आईडी या पंजीकरण संदर्भ संख्या का उपयोग करके अपने पास या "
                "पंजीकरण की स्थिति जांच सकते हैं। अपने आवेदन की वर्तमान अनुमोदन स्थिति "
                "देखने के लिए पास स्टेटस पेज पर दर्ज करें।<br><br>"
                "<a href='/pass_status_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "पास स्टेटस पेज पर जाएं</a>"
            )
        return (
            "🛂 <b>Pass Status</b><br><br>"
            "You can check the status of your pass or registration using your "
            "Pass ID or Registration Reference Number. Enter it on the Pass "
            "Status page to see the current approval stage of your "
            "application.<br><br>"
            "<a href='/pass_status_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the Pass Status page</a>"
        )

    if intent == "complaint":
        logging.info("Workflow Match: Transaction Complaints rule triggered — showing info + link "
                      "(navigational shortcut, not manual-derived — the manual has no complaint process content).")
        if is_hindi:
            return (
                "📮 <b>लेनदेन शिकायत</b><br><br>"
                "यदि आपको भुगतान विफलता, वॉलेट कटौती, या किसी अन्य लेनदेन संबंधी समस्या का सामना करना पड़ा है, "
                "तो आप लेनदेन शिकायत दर्ज कर सकते हैं। कृपया निम्नलिखित तैयार रखें:<br><br>"
                "• लेनदेन आईडी (Transaction ID)<br>"
                "• पंजीकृत ईमेल या मोबाइल नंबर<br>"
                "• समस्या का विवरण<br><br>"
                "लेनदेन शिकायत दर्ज करने के लिए नीचे दिए गए लिंक पर क्लिक करें।<br><br>"
                "<a href='/complaint_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "लेनदेन शिकायत पेज पर जाएं</a>"
            )
        return (
            "📮 <b>Transaction Complaints</b><br><br>"
            "If you've experienced a payment failure, wallet deduction, or any "
            "transaction-related issue, you can submit a Transaction Complaint. "
            "Please keep the following ready:<br><br>"
            "• Transaction Reference ID<br>"
             "• Associated Application ID<br>"
              "• Transaction date and time<br>"
            "• Registered email or mobile number<br>"
            "• Description of the issue<br><br>"
            "Click below to submit your complaint.<br><br>"
            "<a href='/complaint_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the Transaction Complaints page</a>"
        )

    if intent == "application_form":
        logging.info("Workflow Match: Application Form rule triggered — showing info + link "
                      "(navigational shortcut, not manual-derived).")
        if is_hindi:
            return (
                "🧾 <b>आवेदन फॉर्म</b><br><br>"
                "आप आवेदन फॉर्म पेज का उपयोग करके नया पास या सेवा आवेदन जमा कर सकते हैं। "
                "आवेदन प्रकार और अपना विवरण भरें, फिर समीक्षा के लिए सबमिट करें।<br><br>"
                "<a href='/application_form_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "आवेदन फॉर्म पेज पर जाएं</a>"
            )
        return (
            "🧾 <b>Application Form</b><br><br>"
            "You can submit a new pass or service application using the "
            "Application Form page. Fill in the application type and your "
            "details, then submit for review.<br><br>"
            "<a href='/application_form_page' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the Application Form page</a>"
        )

    if intent == "contact_us":
        logging.info("Workflow Match: Contact Us rule triggered — showing real contact details + link "
                      "(navigational shortcut, not manual-derived — contact details are not in the APACS manual).")
        if is_hindi:
            return (
                "📞 <b>संपर्क करें</b><br><br>"
                "आप निम्न माध्यमों से चेन्नई पोर्ट अथॉरिटी सहायता टीम से संपर्क कर सकते हैं:<br><br>"
                "☎️ कंट्रोल रूम / हेल्पलाइन: <b>+91 (044) 2536 2201</b><br>"
                "✉️ सहायता ईमेल: <b>support@chennaiport.gov.in</b><br>"
                "🪪 पास सेल (RFID सहायता): <b>passcell@chennaiport.gov.in</b><br><br>"
                "आप हमारे संपर्क फॉर्म का उपयोग करके सीधे एक संदेश भी भेज सकते हैं।<br><br>"
                "<a href='/contact_us' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "संपर्क पेज पर जाएं</a>"
            )
        return (
            "📞 <b>Contact Us</b><br><br>"
            "You can reach the Chennai Port Authority support team through:<br><br>"
            "☎️ Control Room / Helpline: <b>+91 (044) 2536 2201</b><br>"
            "✉️ Support Email: <b>support@chennaiport.gov.in</b><br>"
            "🪪 Pass Cell (RFID Assistance): <b>passcell@chennaiport.gov.in</b><br><br>"
            "You can also send a message directly using our contact form.<br><br>"
            "<a href='/contact_us' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the Contact Us page</a>"
        )

    if intent == "technical_issue":
        logging.info("Workflow Match: Technical Issue rule triggered — showing Contact Us link "
                      "(navigational shortcut, not manual-derived — troubleshooting is not in the APACS manual).")
        if is_hindi:
            return (
                "⚠️ <b>तकनीकी समस्या</b><br><br>"
                "हमें खेद है कि आपको तकनीकी दिक्कत का सामना करना पड़ रहा है। "
                "यदि समस्या बनी रहती है, तो कृपया Contact Us पेज पर जाकर अपना अनुरोध दर्ज करें। "
                "आपका अनुरोध डेटाबेस में सुरक्षित रूप से संग्रहीत होगा और आपको एक "
                "Contact Reference Number मिलेगा, जिससे आप अपने अनुरोध को ट्रैक कर सकते हैं।<br><br>"
                "☎️ कंट्रोल रूम / हेल्पलाइन: <b>+91 (044) 2536 2201</b><br>"
                "✉️ सहायता ईमेल: <b>support@chennaiport.gov.in</b><br><br>"
                "<a href='/contact_us' style='color:#113388; text-decoration:underline; font-weight:600;'>"
                "संपर्क पेज पर जाएं</a>"
            )
        return (
            "⚠️ <b>Technical Issue</b><br><br>"
            "Sorry you're facing a technical issue. If the problem persists, "
            "please submit your request through the Contact Us page. Your request "
            "will be securely stored in the system, and you'll receive a unique "
            "Contact Reference Number so you can track it.<br><br>"
            "☎️ Control Room / Helpline: <b>+91 (044) 2536 2201</b><br>"
            "✉️ Support Email: <b>support@chennaiport.gov.in</b><br><br>"
            "<a href='/contact_us' style='color:#113388; text-decoration:underline; font-weight:600;'>"
            "Go to the Contact Us page</a>"
        )

    if intent == "greeting":
        logging.info("Workflow Match: Greeting rule triggered.")
        if is_hindi:
            return """
नमस्ते! 👋 मैं APACS पोर्टजीनी हूं।<br><br>
आप मुझसे पूछ सकते हैं:<br>
* ड्राइवर पास / वाहन पास<br>
* आवश्यक दस्तावेज़<br>
* गेट एंट्री प्रक्रिया
"""
        return """
Hello! 👋 I am APACS PortGENIE.<br><br>
You can ask me about:<br>
* Driver Pass / Vehicle Pass<br>
* Required Documents<br>
* Gate Entry Process
"""

    if not rag_ready or db is None or llm is None:
        logging.error("Workflow Blocked: User attempted query but RAG engine is uninitialized.")
        return "⚠️ I could not load the APACS documentation context. Please ensure your setup is valid."

    # search_query was already computed above (before the document-signal
    # check / classify_intent call) -- reused here rather than translating
    # the query a second time.
    logging.info(f"Using search query for retrieval: '{search_query}'")

    logging.info("Workflow RAG Step 1: Performing FAISS similarity search...")
    t0 = time.time()
    docs = db.similarity_search_with_score(search_query, k=6)
    faiss_elapsed = time.time() - t0
    logging.info(f"Workflow RAG Step 1 DONE in {faiss_elapsed:.2f}s — found {len(docs)} chunks.")

    for i, (doc, score) in enumerate(docs):
        section = doc.metadata.get("section", "UNKNOWN")
        preview = doc.page_content[:120].replace("\n", " ")
        logging.info(f"  [chunk {i}] distance={score:.4f} section='{section}' preview='{preview}...'")

    RELEVANCE_THRESHOLD = 1.0
    if not docs or docs[0][1] > RELEVANCE_THRESHOLD:
        best_distance = docs[0][1] if docs else None
        logging.info(f"Workflow RAG Step 1b: No sufficiently relevant chunk found "
                      f"(best distance={best_distance}).")
        if is_hindi:
            return (
                "मुझे APACS उपयोगकर्ता मैनुअल में इसके बारे में कुछ नहीं मिला। "
                "मैं गेट पास (व्यक्ति, ड्राइवर, वाहन, नाविक, कार्गो उपकरण, सामग्री "
                "आवागमन), पंजीकरण, दस्तावेज़, भुगतान, ब्लैकलिस्टिंग, या ओवरस्टे नियमों "
                "के बारे में सवालों में मदद कर सकता हूं — बेझिझक इनके बारे में पूछें।"
            )
        return (
            "I couldn't find anything about that in the APACS user manual. "
            "I can help with questions about gate passes (Person, Driver, Vehicle, "
            "Seafarer, Cargo Equipment, Material Movement), registration, documents, "
            "payments, blacklisting, or overstay rules — feel free to ask about those."
        )

    context = "\n\n".join([doc.page_content for doc, _score in docs])

    if is_hindi:
        language_instruction = """
Answer ONLY in Hindi, written in Devanagari script
(उदाहरण: यह हिंदी है).

Do NOT use Roman/Latin letters to spell out Hindi words.
For example, do NOT write "Driver Pass ke liye";
write "ड्राइवर पास के लिए" instead.

Even if the user's question is written in Roman Hindi or Hinglish,
the final answer must be in Hindi using Devanagari script.

Write complete, grammatically correct Hindi sentences.

For short lists of documents, requirements, or conditions, use proper
connecting words such as "और" or "तथा" and include a proper closing
verb or predicate.

Example:
Context: "Driver Pass ● Aadhaar Card Number ● Driving Licence Number"

Correct:
"ड्राइवर पास के लिए आधार कार्ड नंबर और ड्राइविंग लाइसेंस नंबर की
आवश्यकता होती है।"

IMPORTANT — PROCEDURE ANSWERS MUST USE ONLY NUMBERED STEPS:

If the answer describes a procedure, process, application process,
registration process, submission process, payment process, or any
multi-step task, the ENTIRE answer must be presented ONLY as a
numbered list.

DO NOT write an introductory paragraph containing the procedure
before the numbered list.

A short introductory sentence such as
"वेंडर पास के लिए आवेदन करने के लिए निम्नलिखित चरणों का पालन करें:"
is allowed, but DO NOT explain any procedure steps in that introduction.

Each retrieved procedure step MUST appear as a separate numbered item.

If the retrieved context contains 7 steps, the final answer MUST
contain exactly 7 numbered steps.

Do NOT merge two or more retrieved steps into one step.
Do NOT summarize the steps.
Do NOT repeat the procedure before or after the numbered list.
Do NOT omit any retrieved step.

Preserve the original order of all retrieved steps.

Write every step as a complete, grammatically correct Hindi sentence
in Devanagari script.

Required format:

वेंडर पास के लिए आवेदन करने के लिए निम्नलिखित चरणों का पालन करें:

1. पहला चरण।
2. दूसरा चरण।
3. तीसरा चरण।
4. चौथा चरण।
5. पाँचवाँ चरण।
6. छठा चरण।
7. सातवाँ चरण।

Apply this numbered format even if the retrieved context contains
the procedure as a paragraph instead of an already-numbered list.
"""
    else:
        language_instruction ="""
Answer ONLY in English. Write in complete, grammatically correct
sentences — not sentence fragments or a bare list of terms.
Being concise means not padding with unrelated filler — it does NOT
mean dropping items from a list. If the context names multiple
required documents, steps, or conditions, mention every single one,
joined naturally with "and"/"," rather than just listed side by side.

IMPORTANT FORMATTING RULE FOR PROCEDURES:

If the answer describes a procedure, process, or series of steps,
ALWAYS present the answer as a numbered list.

Each step MUST appear on a separate line.

Do NOT combine multiple steps into one paragraph.

Preserve ALL steps from the retrieved context and keep them in their
original logical order.

For example, format a procedure like this:

1. First step.
2. Second step.
3. Third step.
4. Fourth step.

Apply this numbered format even if the retrieved context contains
the procedure as a paragraph instead of an already-numbered list.
"""
    prompt = f"""
{language_instruction}

You are APACS PortGENIE, an AI assistant that answers questions ONLY using the APACS user manual context.
APACS is a system for managing the entry and exit of PEOPLE, VEHICLES, DRIVERS, and MATERIALS at Chennai Port Authority gates — using Person Passes, Driver Passes, Vehicle Passes, Seafarer Passes, Cargo Handling Equipment Passes, and Material Movement Passes.

STRICT RULES:
1. Answer using ONLY the facts in the "Context" section below. Do not use any outside knowledge.
2. Do NOT invent, assume, or make up any information that is not explicitly stated in the context — including names, IDs, statuses, counts, dates, or example data.
3. Do NOT generate example questions, example answers, or hypothetical Q&A pairs. Answer only the single question asked.
4. If the context does not contain the answer to the question, clearly state that the information is not available in the APACS manual. Respond naturally and grammatically in the user's language. Do not guess or fabricate a plausible-sounding answer.

For example, if the context says that a Seafarer Pass requires Passport and CDC documents, but the user asks whether Aadhaar can replace the Passport, answer:
"According to the APACS User Manual, a Seafarer Pass requires a Passport and CDC documents. The manual does not specify that an Aadhaar Card can be used as a substitute for the Passport, so I cannot confirm that Aadhaar can replace the Passport."

If the context contains no relevant information at all, say:
"I couldn't find that specific information in the APACS manual."
Do not guess or fabricate a plausible-sounding answer.
5. When responding in Hindi, use natural, grammatically correct Hindi. Do not translate English sentence structure word-for-word. For example, for an unavailable Driver Pass officer phone number, say:
"APACS मैनुअल में Driver Pass approval के लिए APACS अधिकारी का फोन नंबर उपलब्ध नहीं है।"
6. Keep your answer concise and directly relevant to the question. Do not pad your response with unrelated information from the context.
7. COMPLETENESS IS CRITICAL: if the context lists multiple items, documents, steps, or conditions relevant to the question (e.g. a bulleted list), you MUST include EVERY one of them in your answer — do not summarize down to just one item or drop any item from a list. Re-check your answer against the context before finalizing: if the context shows 2 required documents, your answer must mention both; if it shows 3 steps, your answer must mention all 3.
8. PRESERVE STEP-BY-STEP FORMATTING: if the context presents the answer as a numbered sequence of steps (e.g. an application or approval process), keep that numbering in your answer as a numbered list, with EACH STEP ON ITS OWN LINE (separated by a newline), rather than combining all the steps into a single flowing paragraph or run-on sentence. This makes multi-step procedures easier for the user to follow.

Example of the required numbered-step format:
Context shows: "1. Receive the application link by email. 2. Enter the pass details. 3. Upload supporting documents. 4. Submit the application."
WRONG (do not do this): "You will receive the application link by email, then enter the pass details, upload supporting documents, and submit the application."
CORRECT (do this instead, with a real newline between each numbered line):
1. Receive the application link by email.
2. Enter the pass details.
3. Upload supporting documents.
4. Submit the application.
(this is correct because each step is its own numbered line, not merged into one sentence)

Context:
{context}

Question:
{user_input}

Answer (based only on the context above):"""
    logging.info(f"Workflow RAG Step 2: Sending context and payload to LLM ({LLM_PROVIDER}, model={GROQ_MODEL if LLM_PROVIDER=='groq' else OLLAMA_MODEL})...")
    t1 = time.time()

    try:
        raw_response = llm.invoke(prompt)
    except Exception as e:
        llm_elapsed = time.time() - t1
        error_text = str(e).lower()

        if "rate" in error_text and "limit" in error_text:
            logging.warning(f"Rate limit hit after {llm_elapsed:.2f}s: {e}")
            return (
                "⏳ <b>I'm getting a lot of questions right now!</b><br><br>"
                "Please wait a few seconds and try again — "
                "the assistant briefly hit its request limit."
            )
        elif "429" in error_text:
            logging.warning(f"HTTP 429 (rate limit) after {llm_elapsed:.2f}s: {e}")
            return (
                "⏳ <b>Too many requests at once.</b><br><br>"
                "Please wait a moment and try again."
            )
        else:
            logging.error(f"LLM invocation failed after {llm_elapsed:.2f}s: {e}")
            return (
                "⚠️ <b>Something went wrong generating a response.</b><br><br>"
                "Please try again in a moment. If this keeps happening, "
                "check that the AI service is reachable."
            )

    llm_elapsed = time.time() - t1
    response = raw_response.content if hasattr(raw_response, "content") else raw_response

    total_elapsed = faiss_elapsed + llm_elapsed
    logging.info(
        f"Workflow RAG Step 3 DONE — LLM generation took {llm_elapsed:.2f}s "
        f"(FAISS: {faiss_elapsed:.2f}s, LLM: {llm_elapsed:.2f}s, TOTAL: {total_elapsed:.2f}s)."
    )
    return response
# new code
@app.route('/login', methods=['POST'])
def login():
    data = request.get_json(silent=True) or {}

    username = data.get('username', '').strip()
    password = data.get('password', '')

    # -------------------------------------------------
    # Block administrator from PUBLIC login
    # -------------------------------------------------
    if username == "Priyadarshini_admin":
        logging.warning(
            "Administrator account attempted login through public portal."
        )

        return jsonify({
            "success": False,
            "message": "Invalid username or password."
        }), 401

    # -------------------------------------------------
    # Validate normal user input
    # -------------------------------------------------
    if not username or not password:
        return jsonify({
            "success": False,
            "message": "Username and password are required."
        }), 400

    if len(username) > 100 or len(password) > 200:
        return jsonify({
            "success": False,
            "message": "Invalid username or password."
        }), 400

    # -------------------------------------------------
    # Normal user authentication
    # -------------------------------------------------
    user = find_user_by_username(username)

    if user and check_password_hash(
        user['password_hash'],
        password
    ):
        # Clear any previous admin/user session first
        session.clear()

        session['logged_in'] = True
        session['username'] = username
        session['display_name'] = user['display_name']
        session['is_admin'] = False

        logging.info(
            f"Endpoint Hit: POST /login — "
            f"success for user '{username}'"
        )

        return jsonify({
            "success": True,
            "display_name": user['display_name']
        })

    # -------------------------------------------------
    # Invalid normal-user credentials
    # -------------------------------------------------
    logging.warning(
        f"Endpoint Hit: POST /login — "
        f"failed attempt for user '{username}'"
    )

    return jsonify({
        "success": False,
        "message": "Invalid username or password."
    }), 401
# =====================================================
# ADMIN LOGIN === new code
# =====================================================

@app.route('/admin-login', methods=['GET', 'POST'])
def admin_login():

    ADMIN_USERNAME = "Priyadarshini_admin"

    if request.method == 'GET':
        if (
            session.get('username') == ADMIN_USERNAME
            and session.get('is_admin') is True
        ):
            return redirect(url_for('admin_message'))

        return render_template('admin_login.html')

    data = request.get_json(silent=True) or {}

    username = data.get('username', '').strip()
    password = data.get('password', '')

    if not username or not password:
        return jsonify({
            "success": False,
            "message": "Administrator username and password are required."
        }), 400

    if username != ADMIN_USERNAME:
        return jsonify({
            "success": False,
            "message": "Invalid administrator credentials."
        }), 401

    user = find_user_by_username(username)

    if user is None or not check_password_hash(
        user['password_hash'],
        password
    ):
        return jsonify({
            "success": False,
            "message": "Invalid administrator credentials."
        }), 401

    session.clear()
    session['logged_in'] = True
    session['username'] = username
    session['display_name'] = user['display_name']
    session['is_admin'] = True

    logging.info(
        "Administrator %r authenticated successfully.",
        username
    )

    return jsonify({
        "success": True
    })


@app.route('/logout', methods=['GET', 'POST'])
def logout():
    username = session.get('username', 'unknown')
    session.clear()
    logging.info(f"Endpoint Hit: /logout — user '{username}' signed out")

    if request.method == 'GET':
        return redirect(url_for('index'))

    return jsonify({"success": True})

@app.route('/register', methods=['POST'])
def register():
    data = request.json or {}

    username = data.get('username', '').strip()
    password = data.get('password', '')
    first_name = data.get('first_name', '').strip()
    last_name = data.get('last_name', '').strip()
    entity_name = data.get('entity_name', '').strip()
    user_type = data.get('user_type', '').strip()
    entity_email = data.get('entity_email', '').strip()
    entity_mobile = data.get('entity_mobile', '').strip()

    required_fields = {
        "User Type": user_type,
        "Name of the Entity": entity_name,
        "Username": username,
        "Password": password,
        "First Name": first_name,
        "Last Name": last_name,
    }
    missing = [label for label, value in required_fields.items() if not value]
    if missing:
        return jsonify({
            "success": False,
            "message": f"Missing required field(s): {', '.join(missing)}."
        }), 400

    if len(password) < 6:
        return jsonify({
            "success": False,
            "message": "Password must be at least 6 characters long."
        }), 400

    if not is_valid_username(username):
        return jsonify({
            "success": False,
            "message": "Username must be 3-30 characters and contain only letters, numbers, and underscores."
        }), 400

    if entity_email and not is_valid_email(entity_email):
        return jsonify({
            "success": False,
            "message": "Please enter a valid email address."
        }), 400

    if entity_mobile and not is_valid_mobile(entity_mobile):
        return jsonify({
            "success": False,
            "message": "Please enter a valid 10-digit mobile number."
        }), 400

    if len(entity_name) > 200 or len(first_name) > 100 or len(last_name) > 100:
        return jsonify({
            "success": False,
            "message": "One or more fields exceed the maximum allowed length."
        }), 400

    display_name = f"{first_name} {last_name}".strip()

    success, result = create_user(
        username=username,
        password=password,
        display_name=display_name,
        extra_fields={
            "user_type": user_type,
            "entity_name": entity_name,
            "entity_email": entity_email,
            "entity_mobile": entity_mobile,
        }
    )

    if success:
        reference_number = result
        logging.info(f"Endpoint Hit: POST /register — new account '{username}' "
                     f"created, reference {reference_number}")
        return jsonify({"success": True, "reference_number": reference_number})
    else:
        error_message = result
        logging.warning(f"Endpoint Hit: POST /register — failed for '{username}': {error_message}")
        return jsonify({"success": False, "message": error_message}), 409

def render_complaint_result(success, ticket_number=None, message=None, existing_ticket=None,
                             application_ref=None, transaction_id=None, submitted_on=None):
    """
    The Transaction Complaints form is a native HTML <form method="POST">
    (not a JS fetch call), so the browser navigates directly to this
    route's response -- it needs to return a full HTML page, not JSON.
    This keeps that page self-contained and styled to roughly match the
    rest of the portal, without needing to modify
    Transaction_complaint.html itself.

    existing_ticket: when set, this is specifically the "duplicate open
    complaint" case -- shown with the same structured Ticket Number /
    Status layout as the success page (plus a direct link to view it),
    rather than the plain generic error message used for ordinary
    validation failures (missing fields, bad format, etc.).
    """
    if success:
        submitted_date_str = submitted_on.strftime("%d %b %Y") if submitted_on else ""
        submitted_time_str = submitted_on.strftime("%I:%M %p") if submitted_on else ""
        expected_resolution = get_expected_resolution_date(submitted_on) if submitted_on else "Within 2 Business Days"

        def detail_row(label, value):
            if not value:
                return ""
            return f"""
                <div style="margin-bottom:14px;">
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.5px;color:#64748b;margin-bottom:4px;">
                        {label}
                    </div>
                    <div style="font-size:14px;font-weight:600;color:#1e293b;">
                        {value}
                    </div>
                </div>
            """

        body = f"""
        <div id="complaintReceipt" style="max-width:480px;margin:80px auto;background:#fff;border-radius:16px;
                    padding:36px;box-shadow:0 15px 35px rgba(0,0,0,0.2);text-align:center;
                    font-family:Arial,Helvetica,sans-serif;position:relative;">
            <a href="/my_complaints" title="Close and return to My Complaints" style="position:absolute;
               top:16px;right:16px;color:#94a3b8;text-decoration:none;font-size:20px;
               font-weight:700;line-height:1;">✖</a>
            <div style="font-size:40px;margin-bottom:10px;">✅</div>
            <h2 style="color:#001a3e;margin:0 0 20px 0;">Complaint Registered Successfully</h2>

            <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;
                        padding:20px;margin-bottom:24px;text-align:left;">
                <div style="margin-bottom:14px;">
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.5px;color:#64748b;margin-bottom:4px;">
                        Ticket Number
                    </div>
                    <div style="font-size:20px;font-weight:700;color:#113388;letter-spacing:0.5px;">
                        {ticket_number}
                    </div>
                </div>
                <div style="margin-bottom:14px;">
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.5px;color:#64748b;margin-bottom:4px;">
                        Status
                    </div>
                    <span style="display:inline-block;background:#fef9c3;color:#a16207;
                                 padding:4px 14px;border-radius:12px;font-size:13px;
                                 font-weight:700;text-transform:uppercase;">
                        Open
                    </span>
                </div>
                {detail_row("Application ID", application_ref)}
                {detail_row("Transaction Reference", transaction_id)}
                {detail_row("Submitted On", f"{submitted_date_str}<br>{submitted_time_str}" if submitted_on else "")}
                {detail_row("Expected Resolution", expected_resolution)}
            </div>

            <p style="color:#475569;font-size:13px;margin-bottom:24px;">
                Your complaint has been successfully registered. Please keep your Ticket Number
                for future communication. You can monitor the complaint status from the
                "My Complaints" page.
            </p>
            <div style="display:flex;gap:10px;justify-content:center;flex-wrap:wrap;">
                <a href="/my_complaints" style="display:inline-block;background:#113388;color:#fff;
                   text-decoration:none;padding:12px 20px;border-radius:8px;font-weight:600;
                   font-size:13.5px;">View My Complaints</a>
                <a href="/" style="display:inline-block;background:#e2e8f0;color:#1e293b;
                   text-decoration:none;padding:12px 20px;border-radius:8px;font-weight:600;
                   font-size:13.5px;">Back to Home</a>
                <button onclick="window.print()" style="display:inline-block;background:#f1f5f9;
                   color:#1e293b;border:1px solid #cbd5e1;text-decoration:none;padding:12px 20px;
                   border-radius:8px;font-weight:600;font-size:13.5px;cursor:pointer;
                   font-family:inherit;">🖨 Print Complaint</button>
            </div>
        </div>
        <style>
            @media print {{
                a, button {{ display: none !important; }}
            }}
        </style>
        """
    elif existing_ticket:
        body = f"""
        <div style="max-width:480px;margin:80px auto;background:#fff;border-radius:16px;
                    padding:36px;box-shadow:0 15px 35px rgba(0,0,0,0.2);text-align:center;
                    font-family:Arial,Helvetica,sans-serif;">
            <div style="font-size:40px;margin-bottom:10px;">⚠️</div>
            <h2 style="color:#b3261e;margin:0 0 20px 0;">Complaint Already Exists</h2>

            <div style="background:#f8fafc;border:1px solid #e2e8f0;border-radius:12px;
                        padding:20px;margin-bottom:24px;text-align:left;">
                <div style="margin-bottom:14px;">
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.5px;color:#64748b;margin-bottom:4px;">
                        Ticket Number
                    </div>
                    <div style="font-size:20px;font-weight:700;color:#113388;letter-spacing:0.5px;">
                        {existing_ticket}
                    </div>
                </div>
                <div>
                    <div style="font-size:11px;font-weight:700;text-transform:uppercase;
                                letter-spacing:0.5px;color:#64748b;margin-bottom:4px;">
                        Status
                    </div>
                    <span style="display:inline-block;background:#fef9c3;color:#a16207;
                                 padding:4px 14px;border-radius:12px;font-size:13px;
                                 font-weight:700;text-transform:uppercase;">
                        Open
                    </span>
                </div>
            </div>

            <p style="color:#475569;font-size:13px;margin-bottom:24px;">
                An open complaint already exists for this transaction.<br>
                Please wait until it is resolved, or contact support if this is a different issue.
            </p>
            <a href="/my_complaints" style="display:inline-block;background:#113388;color:#fff;
               text-decoration:none;padding:12px 24px;border-radius:8px;font-weight:600;
               font-size:14px;margin-right:10px;">📋 View Complaint</a>
            <a href="/complaint_page" style="display:inline-block;background:#e2e8f0;color:#1e293b;
               text-decoration:none;padding:12px 24px;border-radius:8px;font-weight:600;
               font-size:14px;">⬅ Back</a>
        </div>
        """
    else:
        body = f"""
        <div style="max-width:480px;margin:80px auto;background:#fff;border-radius:16px;
                    padding:36px;box-shadow:0 15px 35px rgba(0,0,0,0.2);text-align:center;
                    font-family:Arial,Helvetica,sans-serif;">
            <div style="font-size:40px;margin-bottom:10px;">⚠️</div>
            <h2 style="color:#b3261e;margin:0 0 8px 0;">Complaint Not Filed</h2>
            <p style="color:#475569;font-size:14px;margin:0 0 24px 0;">
                {message}
            </p>
            <a href="/complaint_page" style="display:inline-block;background:#113388;color:#fff;
               text-decoration:none;padding:12px 28px;border-radius:8px;font-weight:600;
               font-size:14px;">Go Back</a>
        </div>
        """

    return f"""
    <!DOCTYPE html>
    <html><head><meta charset="UTF-8"><title>PortGENIE - Complaint Status</title></head>
    <body style="margin:0;background:linear-gradient(135deg,#001a3e,#002d66);min-height:100vh;">
        {body}
    </body></html>
    """

@app.route('/submit-complaint', methods=['POST'])
def submit_complaint():
    transaction_id = request.form.get('transaction_id', '').strip()
    application_ref = request.form.get('application_ref', '').strip()
    issue_type = request.form.get('issue_type', '').strip()
    transaction_timestamp = request.form.get('transaction_timestamp', '').strip()
    complaint_details = request.form.get('complaint_details', '').strip()

    required_fields = {
        "Transaction Reference ID": transaction_id,
        "Issue Classification Type": issue_type,
        "Transaction Date & Time": transaction_timestamp,
        "Detailed Problem Description": complaint_details,
    }
    missing = [label for label, value in required_fields.items() if not value]
    if missing:
        logging.warning(f"Endpoint Hit: POST /submit-complaint — rejected, missing: {missing}")
        return render_complaint_result(
            success=False,
            message=f"Missing required field(s): {', '.join(missing)}. Please go back and fill them in."
        ), 400

    # --- Server-side validation (never trust the client) ---
    ALLOWED_ISSUE_TYPES = {
        "payment_failed", "double_charged", "receipt_missing",
        "gateway_timeout", "other"
    }
    if issue_type not in ALLOWED_ISSUE_TYPES:
        logging.warning(f"Endpoint Hit: POST /submit-complaint — rejected, invalid issue_type: '{issue_type}'")
        return render_complaint_result(
            success=False,
            message="Invalid issue category selected. Please go back and choose a valid option."
        ), 400

    try:
        # HTML datetime-local inputs submit as "YYYY-MM-DDTHH:MM"
        datetime.fromisoformat(transaction_timestamp)
    except ValueError:
        logging.warning(f"Endpoint Hit: POST /submit-complaint — rejected, invalid timestamp: '{transaction_timestamp}'")
        return render_complaint_result(
            success=False,
            message="Invalid transaction date/time. Please go back and re-select it."
        ), 400

    if len(complaint_details) > 2000:
        return render_complaint_result(
            success=False,
            message="Problem description is too long (max 2000 characters). Please shorten it."
        ), 400

    if len(transaction_id) > 100 or len(application_ref) > 100:
        return render_complaint_result(
            success=False,
            message="Transaction/Application ID is too long. Please check and try again."
        ), 400

    # --- Business rule: no duplicate OPEN complaint per transaction ---
    existing_ticket = get_open_complaint_for_transaction(transaction_id)
    if existing_ticket:
        logging.warning(f"Endpoint Hit: POST /submit-complaint — rejected duplicate for "
                         f"transaction_id={transaction_id}, existing ticket={existing_ticket}")
        return render_complaint_result(
            success=False,
            existing_ticket=existing_ticket
        ), 409

    username = session.get('username', '')

    ticket_number = create_complaint(
        transaction_id=transaction_id,
        application_ref=application_ref,
        issue_type=issue_type,
        transaction_timestamp=transaction_timestamp,
        complaint_details=complaint_details,
        username=username,
    )

    logging.info(f"Endpoint Hit: POST /submit-complaint — ticket {ticket_number} filed "
                 f"(transaction_id={transaction_id}, issue_type={issue_type}, "
                 f"filed_by='{username or 'anonymous'}')")

    return render_complaint_result(
        success=True,
        ticket_number=ticket_number,
        application_ref=application_ref,
        transaction_id=transaction_id,
        submitted_on=datetime.now()
    )

@app.route('/my_complaints')
def my_complaints():
    username = session.get('username', '')
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")

    raw_complaints = get_complaints_for_user(username)

    complaints = []
    for row in raw_complaints:
        status_class = row['status'].lower().replace(' ', '-')

        try:
            created_at_dt = datetime.fromisoformat(row['created_at'])
            expected_resolution_date = get_expected_resolution_date(created_at_dt)
        except (ValueError, TypeError):
            expected_resolution_date = "Within 2 Business Days"

        complaints.append({
            "ticket_number": row['ticket_number'],
            "transaction_id": row['transaction_id'],
            "application_ref": row['application_ref'],
            "issue_type": row['issue_type'],
            "issue_label": get_issue_label(row['issue_type']),
            "complaint_details": row['complaint_details'],
            "status": row['status'],
            "status_class": status_class,
            "status_message": get_status_message(row['status']),
            "department": get_department_for_issue(row['issue_type']),
            "priority": get_priority_for_issue(row['issue_type']),
            "expected_resolution_date": expected_resolution_date,
            "created_at": row['created_at'],
        })

    logging.info(f"Endpoint Hit: GET /my_complaints — {len(complaints)} complaint(s) "
                 f"for user='{username or 'anonymous'}'")

    return render_template(
        'my_complaints.html',
        complaints=complaints,
        logged_in=bool(username),
        display_name=session.get('display_name', ''),
        background_img=BACKGROUND_IMG,
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time']
    )

@app.route('/submit_application', methods=['POST'])
def submit_application():
    data = request.json or {}

    application_type = data.get('application_type', '').strip()
    contact = data.get('contact', '').strip()
    details = data.get('details', '').strip()

    if not contact or not details:
        return jsonify({
            "success": False,
            "message": "Please fill in your registered contact and application details."
        }), 400

    if not (is_valid_email(contact) or is_valid_mobile(contact)):
        return jsonify({
            "success": False,
            "message": "Registered contact must be a valid email address or 10-digit mobile number."
        }), 400

    if len(details) > 500:
        return jsonify({
            "success": False,
            "message": "Application details are too long (max 500 characters)."
        }), 400

    if len(application_type) > 100:
        return jsonify({
            "success": False,
            "message": "Application type is too long."
        }), 400

    username = session.get('username', '')

    application_id, transaction_id = create_application(
        application_type=application_type or "General Application",
        contact=contact,
        details=details,
        username=username,
    )

    logging.info(f"Endpoint Hit: POST /submit_application — application {application_id} "
                 f"created, transaction {transaction_id} generated "
                 f"(filed_by='{username or 'anonymous'}')")

    return jsonify({
        "success": True,
        "application_id": application_id,
        "transaction_id": transaction_id
    })

@app.route('/get_latest_transaction', methods=['GET'])
def get_latest_transaction():
    username = session.get('username', '')
    row = get_latest_transaction_for_user(username)

    if row is None:
        return jsonify({"has_transaction": False})

    return jsonify({
        "has_transaction": True,
        "transaction_id": row["transaction_id"],
        "application_id": row["application_id"]
    })

@app.route('/')
def index():
    logging.info("Endpoint Hit: GET / (Homepage loading)")
    if 'messages' not in session:
        session['messages'] = []
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")

    if session.get('logged_in'):
        username = session.get('username', '')
        user_complaints = get_complaints_for_user(username)
        applications_count = get_application_count_for_user(username)
        complaints_count = len(user_complaints)
        open_complaints_count = sum(1 for c in user_complaints if c['status'] == 'Open')

        return render_template(
            'home.html',
            background_img=BACKGROUND_IMG,
            avatar_url=AVATAR_URL,
            session_start_time=session['session_start_time'],
            logged_in=True,
            display_name=session.get('display_name', ''),
            applications_count=applications_count,
            complaints_count=complaints_count,
            open_complaints_count=open_complaints_count
        )

    return render_template(
        'index.html',
        background_img=BACKGROUND_IMG,
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time'],
        logged_in=False,
        display_name=''
    )

@app.route('/ask', methods=['POST'])
def ask_bot():
    request_start = time.time()

    user_message = request.json.get('message', '').strip()
    language = request.json.get('language', 'english')

    logging.info(f"Selected Language: {language}")

    if not user_message:
        logging.warning("Endpoint Hit: POST /ask failed due to empty payload.")
        return jsonify({"error": "Empty message"}), 400

    logging.info("Endpoint Hit: POST /ask received user message payload.")
    timestamp = datetime.now().strftime("%I:%M %p")

    bot_response = generate_response(user_message, language)

    if 'messages' not in session:
        session['messages'] = []

    session['messages'].append({"role": "user", "content": user_message, "timestamp": timestamp})
    session['messages'].append({"role": "assistant", "content": bot_response, "timestamp": timestamp})
    session.modified = True

    request_elapsed = time.time() - request_start
    logging.info(f"Session context saved. Returning payload to front-end. TOTAL REQUEST TIME: {request_elapsed:.2f}s")
    return jsonify({
        "response": bot_response,
        "timestamp": timestamp
    })

@app.route('/clear_chat', methods=['POST'])
def clear_chat():
    logging.info("Endpoint Hit: POST /clear_chat initiated by user.")
    session['messages'] = []
    session.modified = True
    return jsonify({"status": "success"})

@app.route('/user_registration')
def user_registration():
    logging.info("Endpoint Hit: GET /user_registration")
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")
    return render_template(
        'user_registration.html',
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time'],
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )

@app.route('/pass_status_page')
def pass_status_page():
    logging.info("Endpoint Hit: GET /pass_status_page")
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")
    return render_template(
        'pass_status.html',
        background_img=PASS_STATUS_BG,
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time'],
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )

@app.route('/complaint_page')
def complaint_page():
    logging.info("Endpoint Hit: GET /complaint_page")
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")
    return render_template(
        'Transaction_complaint.html',
        background_img=BACKGROUND_IMG,
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time'],
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )

@app.route('/application_form_page')
def application_form_page():
    logging.info("Endpoint Hit: GET /application_form_page")
    if 'session_start_time' not in session:
        session['session_start_time'] = datetime.now().strftime("%I:%M %p")
    return render_template(
        'application_form.html',
        background_img=BACKGROUND_IMG,
        avatar_url=AVATAR_URL,
        session_start_time=session['session_start_time'],
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )

ALLOWED_CONTACT_CATEGORIES = {"rfid", "login", "complaint", "general"}

@app.route('/submit_contact_us', methods=['POST'])
def submit_contact_us():
    data = request.json or {}

    full_name = data.get('full_name', '').strip()
    email = data.get('email', '').strip()
    category = data.get('category', '').strip()
    message = data.get('message', '').strip()

    required_fields = {
        "Full Name": full_name,
        "Email Address": email,
        "Query Category": category,
        "Message": message,
    }
    missing = [label for label, value in required_fields.items() if not value]
    if missing:
        return jsonify({
            "success": False,
            "message": f"Missing required field(s): {', '.join(missing)}."
        }), 400

    if not is_valid_email(email):
        return jsonify({
            "success": False,
            "message": "Please enter a valid email address."
        }), 400

    if category not in ALLOWED_CONTACT_CATEGORIES:
        return jsonify({
            "success": False,
            "message": "Invalid query category selected."
        }), 400

    if len(full_name) > 150:
        return jsonify({
            "success": False,
            "message": "Full name is too long."
        }), 400

    if len(message) > 2000:
        return jsonify({
            "success": False,
            "message": "Message is too long (max 2000 characters)."
        }), 400

    username = session.get('username', '')

    reference_number = create_contact_message(
        full_name=full_name,
        email=email,
        category=category,
        message=message,
        username=username,
    )

    logging.info(f"Endpoint Hit: POST /submit_contact_us — message {reference_number} "
                 f"created (category={category}, filed_by='{username or 'anonymous'}')")

    return jsonify({
        "success": True,
        "reference_number": reference_number
    })

@app.route('/contact_us')
def contact_us_page():
    return render_template(
        'contact_us.html',
        background_img=BACKGROUND_IMG,
        avatar_url=AVATAR_URL,
        session_start_time=session.get('session_start_time', ''),
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )

 


    # Only the designated administrator account
    # is permitted through this endpoint.
    if username != ADMIN_USERNAME:

        logging.warning(
            "Rejected admin login attempt for username %r",
            username
        )

        return jsonify({
            "success": False,
            "message": "Invalid administrator credentials."
        }), 401


    user = find_user_by_username(username)


    if user is None:

        return jsonify({
            "success": False,
            "message": "Invalid administrator credentials."
        }), 401


    if not check_password_hash(
        user['password_hash'],
        password
    ):

        return jsonify({
            "success": False,
            "message": "Invalid administrator credentials."
        }), 401


    # Authentication successful
    session.clear()

    session['username'] = username
    session['display_name'] = user['display_name']
    session['is_admin'] = True


    logging.info(
        "Administrator %r authenticated successfully.",
        username
    )


    return jsonify({
        "success": True
    }) 
    # new code  
@app.route('/admin_message')
def admin_message():

    ADMIN_USERNAME = "Priyadarshini_admin"

    # Block anyone who is not the authenticated administrator
    if (
        session.get('username') != ADMIN_USERNAME
        or session.get('is_admin') is not True
    ):
        logging.warning(
            "Blocked non-admin access attempt to /admin_message "
            "(username=%r, is_admin=%r)",
            session.get('username', 'anonymous'),
            session.get('is_admin')
        )

        print(
            f">>> SECURITY: Blocked non-admin access to /admin_message "
            f"(username={session.get('username', 'anonymous')!r}, "
            f"is_admin={session.get('is_admin')!r})",
            flush=True
        )

        return redirect(url_for('index'))

    # Admin is authorized — continue loading dashboard
    conn = get_db_connection()

    contact_messages = conn.execute(
        "SELECT * FROM contact_messages ORDER BY id DESC"
    ).fetchall()

    users = conn.execute(
        "SELECT * FROM users ORDER BY id DESC"
    ).fetchall()

    applications = conn.execute(
        "SELECT * FROM applications ORDER BY id DESC"
    ).fetchall()

    complaints = conn.execute(
        "SELECT * FROM complaints ORDER BY id DESC"
    ).fetchall()

    conn.close()

    logging.info(
        f"Endpoint Hit: GET /admin_message — admin dashboard loaded "
        f"({len(contact_messages)} messages, {len(users)} users, "
        f"{len(applications)} applications, "
        f"{len(complaints)} complaints)."
    )

    return render_template(
        'admin_messages.html',
        contact_messages=contact_messages,
        users=users,
        applications=applications,
        complaints=complaints,
        session_start_time=session.get('session_start_time', ''),
        logged_in=session.get('logged_in', False),
        display_name=session.get('display_name', '')
    )
if __name__ == '__main__':
    print("=" * 60, flush=True)
    print("PortGENIE Flask app starting...", flush=True)
    print("Reloader type: stat (Windows-safe, no watchdog)", flush=True)
    print("If your terminal shows 'watchdog (windowsapi)' instead", flush=True)
    print("of 'stat' below, you are running an OLD copy of app.py", flush=True)
    print("=" * 60, flush=True)
    logging.info("Starting Flask application server on port 5000...")

    PORT = 5000

    try:
        print(f">>> About to bind to http://127.0.0.1:{PORT} ...", flush=True)
        app.run(
            host='127.0.0.1',
            debug=True,
            port=PORT,
            use_reloader=True,
            reloader_type='stat'
        )
    except OSError as e:
        print(f">>> FAILED TO START SERVER: {e}", flush=True)
        print(f">>> This usually means port {PORT} is already in use.", flush=True)
        print(f">>> Run: netstat -ano | findstr :{PORT}", flush=True)
        print(f">>> Then: taskkill /PID <pid> /F", flush=True)
        raise
    except Exception as e:
        print(f">>> UNEXPECTED STARTUP ERROR: {e}", flush=True)
        raise