"""
Seed Script — Wellbeing Detective Academic Dataset

Populates 14 realistic longitudinal journal entries with genuine NLP experiences,
covering sleep, stress, workload, energy, concentration, and physical activity.
Runs the full NLP pipeline (preprocessing, extraction, emotion, semantic embeddings,
explicit relations, temporal context) for each entry so patterns can be discovered immediately.
"""
from __future__ import annotations

import datetime
import logging
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from app.models.database import SessionLocal, create_all_tables
from app.models.journal import JournalEntry
from app.services.analysis_service import analysis_service
from app.services.discovery_service import discovery_service

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DEMO_ENTRIES = [
    {
        "days_ago": 14,
        "text": "I slept for only four hours last night because I was worried about my assignment. I felt exhausted throughout the morning, but after exercising I felt energetic.",
    },
    {
        "days_ago": 13,
        "text": "I had several complex assignments to complete today. I was anxious and couldn't concentrate on my code.",
    },
    {
        "days_ago": 12,
        "text": "I went for a 40-minute morning jog and felt energetic and refreshed afterward.",
    },
    {
        "days_ago": 11,
        "text": "I was very worried about the upcoming exams and found it difficult to focus on studying.",
    },
    {
        "days_ago": 10,
        "text": "Slept only five hours last night due to loud construction. I was sluggish and exhausted all day.",
    },
    {
        "days_ago": 9,
        "text": "I had a very heavy workload at the lab today. I felt stressed and struggled with concentration.",
    },
    {
        "days_ago": 8,
        "text": "I went for a brisk morning walk in the park. Exercising helped boost my energy and lifted my mood.",
    },
    {
        "days_ago": 7,
        "text": "Spent eight hours writing my research paper today. High workload left me feeling anxious and unable to concentrate.",
    },
    {
        "days_ago": 6,
        "text": "Got only four hours of restless sleep because of project deadlines. I felt completely exhausted throughout the lecture.",
    },
    {
        "days_ago": 5,
        "text": "I went to the gym for morning weight training. After working out I felt energized and motivated.",
    },
    {
        "days_ago": 4,
        "text": "I had an enormous amount of coursework to finish. I was overwhelmed by stress and found it nearly impossible to concentrate.",
    },
    {
        "days_ago": 3,
        "text": "I slept for barely 5 hours last night because I stayed up preparing slides. I felt exhausted in the morning.",
    },
    {
        "days_ago": 2,
        "text": "I started the morning with a 30-minute run. Exercising boosted my energy levels for the entire afternoon.",
    },
    {
        "days_ago": 1,
        "text": "Heavy academic deadlines today. I was anxious about my presentation and couldn't maintain my focus.",
    },
]


def seed_dataset(clear_existing: bool = True) -> int:
    """
    Seed the database with longitudinal demo entries and run NLP analysis.
    """
    create_all_tables()
    db = SessionLocal()
    today = datetime.date.today()

    try:
        if clear_existing:
            logger.info("Clearing existing journal entries and patterns...")
            entries = db.query(JournalEntry).all()
            for e in entries:
                db.delete(e)
            db.commit()

        logger.info(f"Inserting and analyzing {len(DEMO_ENTRIES)} longitudinal demo entries...")
        created_ids = []

        for item in DEMO_ENTRIES:
            entry_date = today - datetime.timedelta(days=item["days_ago"])
            entry = JournalEntry(
                entry_text=item["text"],
                entry_date=entry_date,
                processing_status="pending",
                is_demo=True,
            )
            db.add(entry)
            db.commit()
            db.refresh(entry)
            created_ids.append(entry.id)

            # Run NLP pipeline synchronously
            analysis_service.run(entry_id=entry.id, db=db)
            db.refresh(entry)
            logger.info(f"Analyzed entry {entry.id} ({entry.entry_date}): status={entry.processing_status}")

        logger.info("Running initial pattern discovery across processed entries...")
        patterns, total, msg = discovery_service.run_discovery(db=db)
        logger.info(f"Discovery complete: {len(patterns)} patterns discovered from {total} entries. Message: {msg}")

        return len(created_ids)

    finally:
        db.close()


if __name__ == "__main__":
    count = seed_dataset(clear_existing=True)
    print(f"\nSuccessfully seeded and analyzed {count} demo entries.")
