"""
Persistence layer for financial event study analytics.
Persists computed abnormal returns and reaction metrics into fact_event_reactions.
"""

from __future__ import annotations

from datetime import datetime
import logging
from typing import List, Optional
from sqlalchemy import select

from marketpulse.analytics.models import EventStudyResult
from marketpulse.warehouse.database import DatabaseManager
from marketpulse.warehouse.schema import FactEventReactions

logger = logging.getLogger(__name__)


class EventReactionPersister:
    """
    Saves and updates quantitative event reaction findings in the relational warehouse.
    """

    def __init__(self, db_manager: DatabaseManager) -> None:
        self.db = db_manager

    def persist_results(self, results: List[EventStudyResult]) -> int:
        """
        Idempotently inserts or updates computed event reactions in fact_event_reactions.

        Returns:
            Number of reaction records created or updated.
        """
        if not results:
            return 0

        saved_count = 0
        with self.db.get_session() as session:
            for r in results:
                ev_date = datetime.strptime(r.event_date, "%Y-%m-%d").date()

                existing = session.execute(
                    select(FactEventReactions).where(
                        FactEventReactions.event_key == r.event_key
                    )
                ).scalar_one_or_none()

                if existing:
                    existing.company_key = r.company_key
                    existing.event_date = ev_date
                    existing.return_1d = r.return_t_plus_1
                    existing.return_3d = r.car_post_event
                    existing.return_5d = r.car_full_window
                    existing.abnormal_return = r.abnormal_return_t_0
                    existing.cumulative_abnormal_return = r.car_full_window
                else:
                    new_reaction = FactEventReactions(
                        event_key=r.event_key,
                        company_key=r.company_key,
                        event_date=ev_date,
                        return_1d=r.return_t_plus_1,
                        return_3d=r.car_post_event,
                        return_5d=r.car_full_window,
                        abnormal_return=r.abnormal_return_t_0,
                        cumulative_abnormal_return=r.car_full_window,
                    )
                    session.add(new_reaction)

                saved_count += 1

        logger.info(f"Persisted {saved_count} event study reactions into fact_event_reactions.")
        return saved_count
