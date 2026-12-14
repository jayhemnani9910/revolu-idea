"""Domain credibility heuristics."""
import pytest

from adapters.mock_adapters import MockSearchAdapter


@pytest.mark.parametrize(
    "url, score",
    [
        ("https://www.nature.com/articles/x", 0.9),
        ("https://nature.com.evil.xyz/page", 0.5),
        ("https://pubmed.ncbi.nlm.nih.gov/123", 0.9),
        ("https://www.gov.uk/guidance", 0.9),
        ("https://www.nhs.gov.uk/x", 0.9),
        ("https://gov.evil.com/x", 0.5),
        ("https://www.ox.ac.uk/research", 0.9),
        ("https://en.wikipedia.org/wiki/X", 0.7),
        ("https://www.reddit.com/r/x", 0.4),
        ("https://myblog.example.com/post", 0.4),
        ("not a url", 0.3),
    ],
)
def test_credibility_matches_whole_host(url, score):
    assert MockSearchAdapter().calculate_credibility(url, "t") == score
