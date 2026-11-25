"""
News and corporate announcements ingestion collector using RSS feeds.
"""

from datetime import datetime, timezone
import hashlib
import html
import re
import time
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse
import feedparser
import requests

from marketpulse.config import settings
from marketpulse.ingestion.base import BaseCollector, CollectorResult


class NewsCollector(BaseCollector):
    """
    Ingests financial news and material announcements from public RSS feeds.
    Associates articles with tracked Indian IT companies and classifies event categories.
    """

    USER_AGENT = (
        "Mozilla/5.0 (compatible; MarketPulseBot/0.1.0; +https://github.com/marketpulse)"
    )

    def __init__(
        self,
        feeds: Optional[Dict[str, str]] = None,
        company_aliases: Optional[Dict[str, List[str]]] = None,
        event_keywords: Optional[Dict[str, List[str]]] = None,
        timeout_seconds: int = settings.request_timeout_seconds,
        max_retries: int = settings.max_retries,
    ) -> None:
        super().__init__(name="news_data")
        self.feeds = feeds or settings.rss_feeds
        self.company_aliases = company_aliases or settings.company_aliases
        self.event_keywords = event_keywords or settings.event_keywords
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries

    @staticmethod
    def clean_html(raw_html: Optional[str]) -> str:
        """Strips HTML tags and unescapes entities."""
        if not raw_html:
            return ""
        # Remove script and style elements
        cleaned = re.sub(r"<(script|style).*?</\1>", "", raw_html, flags=re.DOTALL | re.IGNORECASE)
        # Remove generic HTML tags
        cleaned = re.sub(r"<[^>]+>", " ", cleaned)
        # Unescape HTML entities (&amp; -> &, &quot; -> ", etc.)
        cleaned = html.unescape(cleaned)
        # Collapse extra whitespace
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned

    @staticmethod
    def generate_content_hash(title: str, url: str) -> str:
        """
        Creates deterministic SHA-256 hash for deduplication.
        Combines normalized title and article URL.
        """
        normalized_str = f"{title.strip().lower()}:{url.strip().lower()}"
        return hashlib.sha256(normalized_str.encode("utf-8")).hexdigest()

    def associate_companies(self, text: str) -> List[str]:
        """
        Identifies which tracked Indian IT companies are mentioned in the text.
        """
        text_lower = text.lower()
        matched: List[str] = []
        for symbol, aliases in self.company_aliases.items():
            for alias in aliases:
                # Use word boundary matching to avoid substring false positives (e.g. 'in' matching 'infy')
                pattern = rf"\b{re.escape(alias.lower())}\b"
                if re.search(pattern, text_lower):
                    matched.append(symbol)
                    break  # Matched this company, continue to next
        return sorted(matched)

    def classify_event(self, text: str) -> str:
        """
        Classifies news article into a corporate announcement / event category.
        """
        text_lower = text.lower()
        for category, keywords in self.event_keywords.items():
            for kw in keywords:
                pattern = rf"\b{re.escape(kw.lower())}\b"
                if re.search(pattern, text_lower):
                    return category
        return "GENERAL"

    @staticmethod
    def parse_published_date(entry: Any) -> str:
        """
        Parses publication date into standard ISO 8601 UTC string.
        """
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            try:
                dt = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
                return dt.isoformat()
            except Exception:
                pass
        elif hasattr(entry, "updated_parsed") and entry.updated_parsed:
            try:
                dt = datetime(*entry.updated_parsed[:6], tzinfo=timezone.utc)
                return dt.isoformat()
            except Exception:
                pass

        # Fallback to current UTC time if date cannot be parsed
        return datetime.now(timezone.utc).isoformat()

    def _fetch_feed_content(self, feed_url: str) -> Optional[str]:
        """Fetches RSS feed XML using requests with configured headers and timeout."""
        headers = {"User-Agent": self.USER_AGENT}
        for attempt in range(1, self.max_retries + 1):
            try:
                response = requests.get(
                    feed_url,
                    headers=headers,
                    timeout=self.timeout_seconds,
                )
                if response.status_code == 200:
                    return response.text
                else:
                    self.logger.warning(
                        f"Feed {feed_url} returned status code {response.status_code} on attempt {attempt}"
                    )
            except Exception as e:
                self.logger.warning(f"Error fetching feed {feed_url} on attempt {attempt}: {e}")
                if attempt < self.max_retries:
                    time.sleep(settings.backoff_factor ** attempt)
        return None

    def collect(
        self,
        only_tracked_companies: bool = False,
        **kwargs: Any,
    ) -> CollectorResult:
        """
        Collects news articles across all configured RSS feeds.

        Args:
            only_tracked_companies: If True, only retains articles that match at least
                                     one tracked IT company. If False, keeps all articles
                                     while tagging company associations.

        Returns:
            CollectorResult containing standardized news records.
        """
        result = CollectorResult(collector_name=self.name, status="IN_PROGRESS")
        result.metadata = {
            "feeds_count": len(self.feeds),
            "only_tracked_companies": only_tracked_companies,
            "feed_names": list(self.feeds.keys()),
        }

        seen_hashes: Set[str] = set()
        collection_timestamp = datetime.now(timezone.utc).isoformat()

        self.logger.info(f"Starting news collection across {len(self.feeds)} RSS feeds")

        for feed_name, feed_url in self.feeds.items():
            try:
                content = self._fetch_feed_content(feed_url)
                if not content:
                    result.errors.append(f"Failed to fetch content from {feed_name} ({feed_url})")
                    continue

                parsed = feedparser.parse(content)
                entries = getattr(parsed, "entries", [])
                self.logger.info(f"Fetched {len(entries)} items from {feed_name}")

                for entry in entries:
                    title = self.clean_html(getattr(entry, "title", ""))
                    raw_summary = getattr(entry, "summary", "") or getattr(entry, "description", "")
                    description = self.clean_html(raw_summary)
                    link = getattr(entry, "link", "").strip()

                    if not title or not link:
                        continue

                    # Deduplication check
                    content_hash = self.generate_content_hash(title, link)
                    if content_hash in seen_hashes:
                        continue
                    seen_hashes.add(content_hash)

                    # Extract metadata and perform associations
                    combined_text = f"{title} {description}"
                    matched_companies = self.associate_companies(combined_text)
                    event_category = self.classify_event(combined_text)
                    published_at = self.parse_published_date(entry)

                    # Filter if only_tracked_companies requested
                    if only_tracked_companies and not matched_companies:
                        continue

                    domain = urlparse(link).netloc

                    record: Dict[str, Any] = {
                        "content_hash": content_hash,
                        "title": title,
                        "description": description,
                        "article_url": link,
                        "source": feed_name,
                        "source_domain": domain,
                        "published_at": published_at,
                        "collected_at": collection_timestamp,
                        "associated_companies": matched_companies,
                        "event_category": event_category,
                        "run_id": result.run_id,
                    }
                    result.data.append(record)

            except Exception as e:
                err_msg = f"Unexpected error processing feed {feed_name}: {str(e)}"
                self.logger.error(err_msg)
                result.errors.append(err_msg)

        result.mark_completed()
        self.logger.info(
            f"News collection completed: {result.records_count} unique articles, "
            f"status={result.status}, errors={len(result.errors)}"
        )
        return result
