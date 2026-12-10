"""
MongoDB Schema for Payment OCR Application
Database: Paytem_ocr
Collections: users, credits, ocr_details, sessions
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional, List, Dict, Any
from enum import Enum
import json
import secrets


# =============================================================================
# COLLECTION: users
# Primary Key: userid (string, unique)
# =============================================================================
@dataclass
class User:
    """User account and authentication"""
    userid: str                    # Primary key (unique) - e.g., "usr_abc123"
    email: str                     # Unique, used for login
    password_hash: str             # Bcrypt/argon2 hash (NEVER store plaintext)
    full_name: str                 # Display name
    phone: Optional[str] = None    # Optional contact
    role: str = "user"             # "user" | "admin" | "premium"
    is_active: bool = True         # Account status
    is_verified: bool = False      # Email verification
    created_at: datetime = field(default_factory=datetime.utcnow)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    last_login: Optional[datetime] = None
    login_count: int = 0
    
    # MongoDB index hints
    @classmethod
    def indexes(cls) -> List[Dict]:
        return [
            {"keys": [("userid", 1)], "unique": True},
            {"keys": [("email", 1)], "unique": True},
        ]


# =============================================================================
# COLLECTION: credits
# Primary Key: userid (references users.userid)
# =============================================================================
class CreditTier(str, Enum):
    FREE = "free"
    STARTER = "starter"
    PRO = "pro"
    ENTERPRISE = "enterprise"


@dataclass
class CreditTransaction:
    """Individual credit movement for audit trail"""
    type: str                      # "purchase" | "usage" | "refund" | "bonus" | "expire"
    amount: int                    # Positive for credit, negative for debit
    balance_after: int             # Running balance
    description: str               # Human-readable reason
    reference_id: Optional[str] = None  # Job ID, order ID, etc.
    created_at: datetime = field(default_factory=datetime.utcnow)


@dataclass
class Credits:
    """User credit balance and transaction history"""
    userid: str                    # Primary key = users.userid (1:1)
    current_balance: int = 0       # Available credits
    total_purchased: int = 0       # Lifetime purchased
    total_used: int = 0            # Lifetime consumed
    tier: CreditTier = CreditTier.FREE
    transactions: List[CreditTransaction] = field(default_factory=list)
    updated_at: datetime = field(default_factory=datetime.utcnow)
    
    @classmethod
    def indexes(cls) -> List[Dict]:
        return [
            {"keys": [("userid", 1)], "unique": True},
        ]


# =============================================================================
# COLLECTION: ocr_details
# Primary Key: userid (references users.userid)
# Each document = one OCR job session
# =============================================================================
class OcrJobStatus(str, Enum):
    PENDING = "pending"
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class OcrItemStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    ERROR = "error"


@dataclass
class OcrItem:
    """Single image within a job"""
    item_id: str                   # UP-... upload ID
    filename: str
    status: OcrItemStatus = OcrItemStatus.QUEUED
    progress: int = 0
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    chars_out: int = 0
    tokens_est: int = 0
    created_at: datetime = field(default_factory=datetime.utcnow)
    completed_at: Optional[datetime] = None


@dataclass
class OcrJob:
    """OCR processing job (batch of images)"""
    job_id: str                    # BATCH-...
    userid: str                    # Owner
    status: OcrJobStatus = OcrJobStatus.PENDING
    items: List[OcrItem] = field(default_factory=list)
    total: int = 0
    completed: int = 0
    failed: int = 0
    credits_used: int = 0
    options: Dict[str, Any] = field(default_factory=dict)  # sections, conf, etc.
    created_at: datetime = field(default_factory=datetime.utcnow)
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
    
    @classmethod
    def indexes(cls) -> List[Dict]:
        return [
            {"keys": [("userid", 1), ("created_at", -1)]},
            {"keys": [("job_id", 1)], "unique": True},
            {"keys": [("userid", 1), ("status", 1)]},
        ]


# =============================================================================
# COLLECTION: sessions
# Primary Key: session_id (string, unique)
# TTL Index: expires_at (auto-delete after 30 min inactivity)
# =============================================================================
@dataclass
class Session:
    """User session for cookie-based auth"""
    session_id: str                    # Primary key (unique) - e.g., "ses_abc123"
    userid: str                        # FK to users.userid
    created_at: datetime = field(default_factory=datetime.utcnow)
    expires_at: datetime = field(default_factory=lambda: datetime.utcnow() + timedelta(minutes=30))
    user_agent: Optional[str] = None
    ip: Optional[str] = None
    
    @classmethod
    def indexes(cls) -> List[Dict]:
        return [
            {"keys": [("session_id", 1)], "unique": True},
            {"keys": [("userid", 1)]},
            # TTL index - MongoDB auto-deletes when expires_at < now
            {"keys": [("expires_at", 1)], "expireAfterSeconds": 0},
        ]


def generate_session_id() -> str:
    """Generate a cryptographically secure session ID"""
    return f"ses_{secrets.token_urlsafe(24)}"


def generate_userid() -> str:
    """Generate a user ID"""
    return f"usr_{secrets.token_urlsafe(12)}"


# =============================================================================
# SERIALIZATION HELPERS
# =============================================================================
def user_to_doc(u: User) -> Dict:
    return {
        "userid": u.userid,
        "email": u.email,
        "password_hash": u.password_hash,
        "full_name": u.full_name,
        "phone": u.phone,
        "role": u.role,
        "is_active": u.is_active,
        "is_verified": u.is_verified,
        "created_at": u.created_at,
        "updated_at": u.updated_at,
        "last_login": u.last_login,
        "login_count": u.login_count,
    }


def doc_to_user(d: Dict) -> User:
    return User(
        userid=d["userid"],
        email=d["email"],
        password_hash=d["password_hash"],
        full_name=d["full_name"],
        phone=d.get("phone"),
        role=d.get("role", "user"),
        is_active=d.get("is_active", True),
        is_verified=d.get("is_verified", False),
        created_at=d.get("created_at", datetime.utcnow()),
        updated_at=d.get("updated_at", datetime.utcnow()),
        last_login=d.get("last_login"),
        login_count=d.get("login_count", 0),
    )


def credits_to_doc(c: Credits) -> Dict:
    return {
        "userid": c.userid,
        "current_balance": c.current_balance,
        "total_purchased": c.total_purchased,
        "total_used": c.total_used,
        "tier": c.tier.value,
        "transactions": [
            {
                "type": t.type,
                "amount": t.amount,
                "balance_after": t.balance_after,
                "description": t.description,
                "reference_id": t.reference_id,
                "created_at": t.created_at,
            }
            for t in c.transactions
        ],
        "updated_at": c.updated_at,
    }


def doc_to_credits(d: Dict) -> Credits:
    return Credits(
        userid=d["userid"],
        current_balance=d.get("current_balance", 0),
        total_purchased=d.get("total_purchased", 0),
        total_used=d.get("total_used", 0),
        tier=CreditTier(d.get("tier", "free")),
        transactions=[
            CreditTransaction(
                type=t["type"],
                amount=t["amount"],
                balance_after=t["balance_after"],
                description=t["description"],
                reference_id=t.get("reference_id"),
                created_at=t.get("created_at", datetime.utcnow()),
            )
            for t in d.get("transactions", [])
        ],
        updated_at=d.get("updated_at", datetime.utcnow()),
    )


def ocr_job_to_doc(j: OcrJob) -> Dict:
    return {
        "job_id": j.job_id,
        "userid": j.userid,
        "status": j.status.value,
        "items": [
            {
                "item_id": it.item_id,
                "filename": it.filename,
                "status": it.status.value,
                "progress": it.progress,
                "result": it.result,
                "error": it.error,
                "chars_out": it.chars_out,
                "tokens_est": it.tokens_est,
                "created_at": it.created_at,
                "completed_at": it.completed_at,
            }
            for it in j.items
        ],
        "total": j.total,
        "completed": j.completed,
        "failed": j.failed,
        "credits_used": j.credits_used,
        "options": j.options,
        "created_at": j.created_at,
        "started_at": j.started_at,
        "completed_at": j.completed_at,
    }


def doc_to_ocr_job(d: Dict) -> OcrJob:
    return OcrJob(
        job_id=d["job_id"],
        userid=d["userid"],
        status=OcrJobStatus(d.get("status", "pending")),
        items=[
            OcrItem(
                item_id=it["item_id"],
                filename=it["filename"],
                status=OcrItemStatus(it.get("status", "queued")),
                progress=it.get("progress", 0),
                result=it.get("result"),
                error=it.get("error"),
                chars_out=it.get("chars_out", 0),
                tokens_est=it.get("tokens_est", 0),
                created_at=it.get("created_at", datetime.utcnow()),
                completed_at=it.get("completed_at"),
            )
            for it in d.get("items", [])
        ],
        total=d.get("total", 0),
        completed=d.get("completed", 0),
        failed=d.get("failed", 0),
        credits_used=d.get("credits_used", 0),
        options=d.get("options", {}),
        created_at=d.get("created_at", datetime.utcnow()),
        started_at=d.get("started_at"),
        completed_at=d.get("completed_at"),
    )


def session_to_doc(s: Session) -> Dict:
    return {
        "session_id": s.session_id,
        "userid": s.userid,
        "created_at": s.created_at,
        "expires_at": s.expires_at,
        "user_agent": s.user_agent,
        "ip": s.ip,
    }


def doc_to_session(d: Dict) -> Session:
    return Session(
        session_id=d["session_id"],
        userid=d["userid"],
        created_at=d.get("created_at", datetime.utcnow()),
        expires_at=d.get("expires_at", datetime.utcnow() + timedelta(minutes=30)),
        user_agent=d.get("user_agent"),
        ip=d.get("ip"),
    )


# =============================================================================
# COLLECTION NAMES & DB NAME
# =============================================================================
DB_NAME = "Paytem_ocr"
COL_USERS = "users"
COL_CREDITS = "credits"
COL_OCR = "ocr_details"
COL_SESSIONS = "sessions"


# =============================================================================
# INDEX CREATION (run once at startup)
# =============================================================================
async def ensure_indexes(db) -> None:
    """Create all required indexes. Safe to call on every startup."""
    # users
    await db[COL_USERS].create_index("userid", unique=True)
    await db[COL_USERS].create_index("email", unique=True)
    
    # credits
    await db[COL_CREDITS].create_index("userid", unique=True)
    
    # ocr_details
    await db[COL_OCR].create_index([("userid", 1), ("created_at", -1)])
    await db[COL_OCR].create_index("job_id", unique=True)
    await db[COL_OCR].create_index([("userid", 1), ("status", 1)])
    
    # sessions (TTL index on expires_at)
    await db[COL_SESSIONS].create_index("session_id", unique=True)
    await db[COL_SESSIONS].create_index("userid")
    await db[COL_SESSIONS].create_index("expires_at", expireAfterSeconds=0)
    
    print("[OK] MongoDB indexes ensured")


# =============================================================================
# USAGE EXAMPLE
# =============================================================================
if __name__ == "__main__":
    print("MongoDB Schema for Paytem_ocr")
    print("=" * 50)
    print(f"Database: {DB_NAME}")
    print(f"Collections: {COL_USERS}, {COL_CREDITS}, {COL_OCR}")
    print()
    print("Collections:")
    print("  users        - userid (PK), email, password_hash, profile")
    print("  credits      - userid (PK), balance, tier, transaction history")
    print("  ocr_details  - userid (FK), job_id (PK), items[], credits_used")