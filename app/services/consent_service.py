"""
Consent Service — Manages explicit, persistent user consent for Gemini API transmission.
"""
from __future__ import annotations

import datetime
import logging
from typing import Any, Dict

from sqlalchemy.orm import Session

from app.models.consent import PrivacyConsent

logger = logging.getLogger(__name__)

POLICY_VERSION = "2.0"
CONSENT_DISCLOSURE = (
    "Wellbeing Detective uses Google's Gemini API for language understanding. "
    "When consent is granted, only the text of the journal entry being analyzed (and its entry date) "
    "is transmitted to Google's Gemini API. Sentence embeddings (MiniLM), statistical pattern discovery, "
    "and database storage remain local."
)


def get_consent_record(db: Session) -> PrivacyConsent:
    """Return the persistent PrivacyConsent record (creating default unconsented row if absent)."""
    record = db.get(PrivacyConsent, 1)
    if record is None:
        record = PrivacyConsent(id=1, consent_given=False, policy_version=POLICY_VERSION)
        db.add(record)
        db.commit()
        db.refresh(record)
    return record


def is_consent_granted(db: Session) -> bool:
    """Return True if the user has explicitly granted consent for Gemini API transmission."""
    record = get_consent_record(db)
    return bool(record.consent_given)


def set_consent(db: Session, granted: bool) -> PrivacyConsent:
    """Grant or revoke explicit consent and persist timestamps."""
    record = get_consent_record(db)
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    record.consent_given = bool(granted)
    record.policy_version = POLICY_VERSION
    if granted:
        record.consented_at = now
        record.revoked_at = None
        logger.info("User granted explicit consent for Gemini API journal analysis.")
    else:
        record.revoked_at = now
        logger.info("User revoked consent for Gemini API journal analysis.")
    record.updated_at = now
    db.commit()
    db.refresh(record)
    return record


def get_consent_status_dict(db: Session) -> Dict[str, Any]:
    """Return a serializable consent status payload for API responses."""
    record = get_consent_record(db)
    return {
        "consent_given": bool(record.consent_given),
        "policy_version": record.policy_version,
        "consented_at": record.consented_at.isoformat() if record.consented_at else None,
        "revoked_at": record.revoked_at.isoformat() if record.revoked_at else None,
        "disclosure": CONSENT_DISCLOSURE,
    }
