"""
src/sentiment.py
Market sentiment analysis using Google News RSS + VADER NLP.
Returns structured sentiment data; rendering is handled by the caller.
"""

import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class HeadlineScore:
    title: str
    link: str
    compound: float  # VADER compound score: -1 (bearish) → +1 (bullish)

    @property
    def emoji(self) -> str:
        if self.compound >= 0.05:
            return "🟢"
        if self.compound <= -0.05:
            return "🔴"
        return "⚪"


@dataclass
class SentimentReport:
    ticker: str
    headlines: list[HeadlineScore] = field(default_factory=list)
    average_score: float = 0.0
    error: str | None = None

    @property
    def label(self) -> str:
        if self.average_score >= 0.1:
            return "Bullish"
        if self.average_score <= -0.1:
            return "Bearish"
        return "Neutral"


def fetch_sentiment(ticker: str, max_headlines: int = 8) -> SentimentReport:
    """Fetch and score recent news headlines for a given ticker.

    Uses Google News RSS for headline retrieval and VADER for sentiment
    scoring. Both dependencies are optional at import time — a graceful
    error message is returned if they are unavailable.

    Parameters
    ----------
    ticker : str
        Stock / crypto ticker symbol, e.g. ``"AAPL"``.
    max_headlines : int
        Maximum number of headlines to process (default 8).

    Returns
    -------
    SentimentReport
        Structured report containing scored headlines and an aggregate score.
    """
    report = SentimentReport(ticker=ticker)

    try:
        import feedparser  # type: ignore
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer  # type: ignore
    except ImportError as exc:
        report.error = f"Missing dependency: {exc}. Run `pip install feedparser vaderSentiment`."
        logger.warning(report.error)
        return report

    try:
        rss_url = (
            f"https://news.google.com/rss/search"
            f"?q={ticker}+stock&hl=en-US&gl=US&ceid=US:en"
        )
        feed = feedparser.parse(rss_url)
        entries = feed.entries[:max_headlines]

        if not entries:
            report.error = "No recent headlines found."
            return report

        analyzer = SentimentIntensityAnalyzer()
        total = 0.0

        for entry in entries:
            # Google News appends "- Source Name" — strip it for cleaner display
            title = entry.title.split(" - ")[0].strip()
            compound = analyzer.polarity_scores(title)["compound"]
            report.headlines.append(HeadlineScore(title=title, link=entry.link, compound=compound))
            total += compound

        report.average_score = total / len(report.headlines)
        logger.info(
            "Sentiment for %s: %.3f (%s) from %d headlines",
            ticker,
            report.average_score,
            report.label,
            len(report.headlines),
        )

    except Exception as exc:  # noqa: BLE001
        report.error = f"Sentiment fetch failed: {exc}"
        logger.error(report.error)

    return report
