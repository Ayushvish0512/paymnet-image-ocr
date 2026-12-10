"""
MongoDB async connection & repository layer for Payment OCR backend.
Uses Motor (async MongoDB driver) with connection pooling.
"""
import os
import logging
from contextlib import asynccontextmanager
from typing import Optional, List, Dict, Any
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase
from pymongo.errors import DuplicateKeyError, PyMongoError

from mongo_schema import (
    DB_NAME, COL_USERS, COL_CREDITS, COL_OCR, COL_SESSIONS,
    User, Credits, CreditTransaction, CreditTier,
    OcrJob, OcrItem, OcrJobStatus, OcrItemStatus,
    Session,
    user_to_doc, doc_to_user,
    credits_to_doc, doc_to_credits,
    ocr_job_to_doc, doc_to_ocr_job,
    session_to_doc, doc_to_session,
    generate_session_id, generate_userid,
    ensure_indexes,
)

logger = logging.getLogger(__name__)

# ─── Connection ──────────────────────────────────────────────────────────────
_client: Optional[AsyncIOMotorClient] = None
_db: Optional[AsyncIOMotorDatabase] = None


def get_mongo_uri() -> str:
    """Read MongoDB URI from env (Render sets MONGODB_URI)."""
    uri = os.getenv("MONGODB_URI")
    if not uri:
        raise RuntimeError("MONGODB_URI environment variable not set")
    return uri


async def init_mongo() -> AsyncIOMotorDatabase:
    """Initialize MongoDB connection pool and ensure indexes."""
    global _client, _db
    if _db is not None:
        return _db
    
    uri = get_mongo_uri()
    _client = AsyncIOMotorClient(
        uri,
        maxPoolSize=20,
        minPoolSize=2,
        maxIdleTimeMS=30000,
        serverSelectionTimeoutMS=10000,
        connectTimeoutMS=10000,
    )
    _db = _client[DB_NAME]
    
    # Verify connection
    await _client.admin.command("ping")
    logger.info(f"MongoDB connected: {DB_NAME}")
    
    # Ensure indexes
    await ensure_indexes(_db)
    
    return _db


async def close_mongo() -> None:
    """Close connection pool."""
    global _client, _db
    if _client:
        _client.close()
        _client = None
        _db = None
        logger.info("MongoDB connection closed")


def get_db() -> AsyncIOMotorDatabase:
    """Get database instance (must call init_mongo first)."""
    if _db is None:
        raise RuntimeError("MongoDB not initialized. Call init_mongo() first.")
    return _db


# ─── Repository Classes ──────────────────────────────────────────────────────

class UserRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db[COL_USERS]
    
    async def create(self, user: User) -> User:
        try:
            await self.col.insert_one(user_to_doc(user))
            return user
        except DuplicateKeyError as e:
            if "userid" in str(e):
                raise ValueError(f"User ID already exists: {user.userid}")
            if "email" in str(e):
                raise ValueError(f"Email already registered: {user.email}")
            raise
    
    async def get_by_userid(self, userid: str) -> Optional[User]:
        doc = await self.col.find_one({"userid": userid})
        return doc_to_user(doc) if doc else None
    
    async def get_by_email(self, email: str) -> Optional[User]:
        doc = await self.col.find_one({"email": email})
        return doc_to_user(doc) if doc else None
    
    async def update_login(self, userid: str) -> None:
        await self.col.update_one(
            {"userid": userid},
            {"$set": {"last_login": datetime.utcnow()}, "$inc": {"login_count": 1}}
        )
    
    async def update(self, userid: str, data: Dict) -> bool:
        data["updated_at"] = datetime.utcnow()
        result = await self.col.update_one({"userid": userid}, {"$set": data})
        return result.modified_count > 0


class CreditsRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db[COL_CREDITS]
    
    async def get_or_create(self, userid: str) -> Credits:
        doc = await self.col.find_one({"userid": userid})
        if doc:
            return doc_to_credits(doc)
        # Create default credits for new user
        credits = Credits(userid=userid, current_balance=10, tier=CreditTier.FREE)  # 10 free credits
        await self.col.insert_one(credits_to_doc(credits))
        return credits
    
    async def add_credits(self, userid: str, amount: int, description: str, reference_id: str = None) -> Credits:
        """Add credits (positive) or deduct (negative amount). Returns updated credits."""
        credits = await self.get_or_create(userid)
        new_balance = credits.current_balance + amount
        if new_balance < 0:
            raise ValueError("Insufficient credits")
        
        tx = CreditTransaction(
            type="usage" if amount < 0 else "purchase",
            amount=amount,
            balance_after=new_balance,
            description=description,
            reference_id=reference_id,
        )
        credits.transactions.append(tx)
        credits.current_balance = new_balance
        if amount < 0:
            credits.total_used += abs(amount)
        else:
            credits.total_purchased += amount
        credits.updated_at = datetime.utcnow()
        
        await self.col.update_one(
            {"userid": userid},
            {"$set": credits_to_doc(credits)},
            upsert=True
        )
        return credits
    
    async def set_tier(self, userid: str, tier: CreditTier) -> Credits:
        credits = await self.get_or_create(userid)
        credits.tier = tier
        credits.updated_at = datetime.utcnow()
        await self.col.update_one({"userid": userid}, {"$set": credits_to_doc(credits)}, upsert=True)
        return credits


class OcrRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db[COL_OCR]
    
    async def create_job(self, job: OcrJob) -> OcrJob:
        await self.col.insert_one(ocr_job_to_doc(job))
        return job
    
    async def get_job(self, job_id: str) -> Optional[OcrJob]:
        doc = await self.col.find_one({"job_id": job_id})
        return doc_to_ocr_job(doc) if doc else None
    
    async def get_user_jobs(self, userid: str, limit: int = 50, skip: int = 0) -> List[OcrJob]:
        cursor = self.col.find({"userid": userid}).sort("created_at", -1).skip(skip).limit(limit)
        return [doc_to_ocr_job(doc) async for doc in cursor]
    
    async def get_active_job(self, userid: str) -> Optional[OcrJob]:
        doc = await self.col.find_one(
            {"userid": userid, "status": {"$in": ["pending", "queued", "processing"]}},
            sort=[("created_at", -1)]
        )
        return doc_to_ocr_job(doc) if doc else None
    
    async def update_job(self, job: OcrJob) -> bool:
        result = await self.col.replace_one({"job_id": job.job_id}, ocr_job_to_doc(job))
        return result.modified_count > 0
    
    async def update_item_result(self, job_id: str, item_id: str, result: Dict, status: OcrItemStatus,
                                 progress: int = 100, error: str = None, chars: int = 0, tokens: int = 0) -> bool:
        update = {
            "$set": {
                f"items.$.status": status.value,
                f"items.$.progress": progress,
                f"items.$.result": result,
                f"items.$.error": error,
                f"items.$.chars_out": chars,
                f"items.$.tokens_est": tokens,
                f"items.$.completed_at": datetime.utcnow() if status in (OcrItemStatus.DONE, OcrItemStatus.ERROR) else None,
            }
        }
        result = await self.col.update_one(
            {"job_id": job_id, "items.item_id": item_id},
            update
        )
        return result.modified_count > 0
    
    async def increment_completed(self, job_id: str, success: bool = True) -> bool:
        inc = {"completed": 1} if success else {"failed": 1}
        result = await self.col.update_one({"job_id": job_id}, {"$inc": inc})
        return result.modified_count > 0
    
    async def set_job_status(self, job_id: str, status: OcrJobStatus, credits_used: int = 0) -> bool:
        update = {
            "$set": {
                "status": status.value,
                "credits_used": credits_used,
            }
        }
        if status in (OcrJobStatus.PROCESSING,):
            update["$set"]["started_at"] = datetime.utcnow()
        if status in (OcrJobStatus.COMPLETED, OcrJobStatus.FAILED):
            update["$set"]["completed_at"] = datetime.utcnow()
        result = await self.col.update_one({"job_id": job_id}, update)
        return result.modified_count > 0


class SessionRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.col = db[COL_SESSIONS]
    
    async def create(self, userid: str, user_agent: str = None, ip: str = None) -> Session:
        session = Session(
            session_id=generate_session_id(),
            userid=userid,
            user_agent=user_agent,
            ip=ip,
        )
        await self.col.insert_one(session_to_doc(session))
        return session
    
    async def get(self, session_id: str) -> Optional[Session]:
        doc = await self.col.find_one({"session_id": session_id})
        return doc_to_session(doc) if doc else None
    
    async def get_valid(self, session_id: str) -> Optional[Session]:
        """Get session only if not expired"""
        doc = await self.col.find_one({
            "session_id": session_id,
            "expires_at": {"$gt": datetime.utcnow()}
        })
        return doc_to_session(doc) if doc else None
    
    async def refresh(self, session_id: str) -> Optional[Session]:
        """Extend session expiry by 30 minutes"""
        new_expires = datetime.utcnow() + timedelta(minutes=30)
        result = await self.col.find_one_and_update(
            {"session_id": session_id, "expires_at": {"$gt": datetime.utcnow()}},
            {"$set": {"expires_at": new_expires}},
            return_document=True
        )
        return doc_to_session(result) if result else None
    
    async def delete(self, session_id: str) -> bool:
        result = await self.col.delete_one({"session_id": session_id})
        return result.deleted_count > 0
    
    async def delete_all_for_user(self, userid: str) -> int:
        result = await self.col.delete_many({"userid": userid})
        return result.deleted_count


# ─── FastAPI Lifespan Integration ────────────────────────────────────────────

@asynccontextmanager
async def mongo_lifespan(app):
    """FastAPI lifespan handler for MongoDB connection."""
    await init_mongo()
    yield
    await close_mongo()


def get_user_repo() -> UserRepository:
    return UserRepository(get_db())


def get_credits_repo() -> CreditsRepository:
    return CreditsRepository(get_db())


def get_ocr_repo() -> OcrRepository:
    return OcrRepository(get_db())


def get_session_repo() -> SessionRepository:
    return SessionRepository(get_db())