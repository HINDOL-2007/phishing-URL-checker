from rules import (
    has_at_symbol,
    has_excessive_length,
    has_ip_address_host,
    has_suspicious_keyword,
    has_too_many_dots_in_host,
)

# Named threshold constant so the cutoff score is easy to read and change later.
SUSPICIOUS_SCORE_THRESHOLD = 3

# Ordered pairs of (rule_name, rule_function) keep scoring deterministic and readable.
RULE_CHECKS = (
    ("excessive_length", has_excessive_length),
    ("at_symbol", has_at_symbol),
    ("ip_address_host", has_ip_address_host),
    ("suspicious_keyword", has_suspicious_keyword),
    ("too_many_dots_in_host", has_too_many_dots_in_host),
)


def score_url(url: str) -> dict:
    """Evaluate all rules on a URL and return score, triggered rules, and label."""
    triggered_rules = []
    score = 0

    # Each triggered rule adds 1 point and appends its name to the list.
    for rule_name, rule_func in RULE_CHECKS:
        if rule_func(url):
            score += 1
            triggered_rules.append(rule_name)

    # Label is "suspicious" at score >= SUSPICIOUS_SCORE_THRESHOLD, else "safe".
    label = "suspicious" if score >= SUSPICIOUS_SCORE_THRESHOLD else "safe"

    return {
        "score": score,
        "rules_triggered": triggered_rules,
        "label": label,
    }


if __name__ == "__main__":
    test_cases = [
        "https://example.com",
        "http://192.168.1.1:8080/login/verify/account",
        "http://a.b.c.d.e.example.com/update/login",
    ]

    for item in test_cases:
        result = score_url(item)
        print(f"{item} -> {result}")