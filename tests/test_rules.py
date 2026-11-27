
import sys
from pathlib import Path
sys.path.append("src")

# Add src/ to sys.path so running `python tests/test_rules.py` directly works
# from any working directory without needing extra environment flags.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rules import (  # noqa: E402
    has_at_symbol,
    has_excessive_length,
    has_ip_address_host,
    has_suspicious_keyword,
    has_too_many_dots_in_host,
)
from scoring import score_url  # noqa: E402

# Hand-crafted set of 10 test URLs covering normal cases, edge cases,
# empty/whitespace strings, ports, uppercase letters, and invalid IPs (>255).
TEST_CASES = [
    {
        "url": "https://example.com",
        "expected_score": 0,
        "expected_rules": [],
        "expected_label": "safe",
    },
    {
        "url": "   ",
        "expected_score": 0,
        "expected_rules": [],
        "expected_label": "safe",
    },
    {
        "url": "",
        "expected_score": 0,
        "expected_rules": [],
        "expected_label": "safe",
    },
    {
        "url": "http://192.168.1.1:8080/LOGIN/verify/account",
        "expected_score": 2,
        "expected_rules": ["ip_address_host", "suspicious_keyword"],
        "expected_label": "safe",
    },
    {
        "url": "http://256.300.999.1/login",
        "expected_score": 1,
        "expected_rules": ["suspicious_keyword"],
        "expected_label": "safe",
    },
    {
        "url": "http://a.b.c.d.e.example.com/update/secure",
        "expected_score": 2,
        "expected_rules": ["suspicious_keyword", "too_many_dots_in_host"],
        "expected_label": "safe",
    },
    {
        "url": "http://user@10.0.0.1/verify/login/account",
        "expected_score": 3,
        "expected_rules": ["at_symbol", "ip_address_host", "suspicious_keyword"],
        "expected_label": "suspicious",
    },
    {
        "url": "HTTPS://SUB1.SUB2.SUB3.SUB4.SUB5.EXAMPLE.COM:9000/UPDATE",
        "expected_score": 2,
        "expected_rules": ["suspicious_keyword", "too_many_dots_in_host"],
        "expected_label": "safe",
    },
    {
        "url": "https://example.com/" + ("x" * 70) + "/verify",
        "expected_score": 2,
        "expected_rules": ["excessive_length", "suspicious_keyword"],
        "expected_label": "safe",
    },
    {
        "url": "http://192.168.0.10/login/account/update/" + ("z" * 60),
        "expected_score": 3,
        "expected_rules": [
            "excessive_length",
            "ip_address_host",
            "suspicious_keyword",
        ],
        "expected_label": "suspicious",
    },
]


def run_tests() -> None:
    """Execute simple assert checks across all 10 hand-made test cases."""
    assert len(TEST_CASES) == 10, "Expected exactly 10 hand-made test cases."

    # Verify individual rule functions on specific edge cases.
    assert has_excessive_length("") is False
    assert has_excessive_length("   ") is False
    assert has_at_symbol("user@example.com") is True
    assert has_ip_address_host("192.168.1.1:8080") is True
    assert has_ip_address_host("256.300.999.1") is False
    assert has_suspicious_keyword("HTTPS://EXAMPLE.COM/VERIFY") is True
    assert has_too_many_dots_in_host("http://a.b.c.d.e.example.com") is True
    assert has_too_many_dots_in_host("https://example.com/a.b.c.d.e.txt") is False

    # Verify full scoring and label output across all 10 cases.
    for case in TEST_CASES:
        result = score_url(case["url"])
        assert result["score"] == case["expected_score"], (
            f"Score mismatch for {case['url']!r}: "
            f"got {result['score']}, expected {case['expected_score']}"
        )
        assert result["rules_triggered"] == case["expected_rules"], (
            f"Rules mismatch for {case['url']!r}: "
            f"got {result['rules_triggered']}, expected {case['expected_rules']}"
        )
        assert result["label"] == case["expected_label"], (
            f"Label mismatch for {case['url']!r}: "
            f"got {result['label']}, expected {case['expected_label']}"
        )

    print(f"All {len(TEST_CASES)} test cases and rule assertions passed.")


if __name__ == "__main__":
    run_tests()