import ipaddress
from urllib.parse import urlparse

# Constants kept at the top so thresholds and keywords are easy to audit or change.
MAX_URL_LENGTH = 75
MAX_HOST_DOTS = 4
SUSPICIOUS_KEYWORDS = ("login", "verify", "secure", "account", "update")


def _extract_host(url: str) -> str:
    """Return the normalized hostname (lowercase, no port) from a URL string."""
    cleaned = url.strip().lower()
    if not cleaned:
        return ""

    # urlparse needs '://' to treat the front part as a network location (netloc)
    # instead of a path when a scheme like http:// or https:// is omitted.
    if "://" not in cleaned:
        cleaned = "http://" + cleaned

    parsed = urlparse(cleaned)
    # parsed.hostname strips the scheme, path, query, and port (such as :8080),
    # and already returns lowercase text when present.
    return parsed.hostname or ""


def has_excessive_length(url: str) -> bool:
    """Rule 1: Return True if the stripped URL is longer than MAX_URL_LENGTH."""
    # Strip outer whitespace so accidental spaces do not skew character count.
    return len(url.strip()) > MAX_URL_LENGTH


def has_at_symbol(url: str) -> bool:
    """Rule 2: Return True if the URL contains '@'."""
    # In URLs, '@' before a host can mislead readers about the real destination host.
    return "@" in url.strip()


def has_ip_address_host(url: str) -> bool:
    """Rule 3: Return True if the host is a valid IPv4 or IPv6 address."""
    host = _extract_host(url)
    if not host:
        return False

    # ipaddress.ip_address() checks structure and numeric bounds (0-255 for IPv4),
    # which avoids false positives like 999.999.1.1 or normal domain names.
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        return False


def has_suspicious_keyword(url: str) -> bool:
    """Rule 4: Return True if any suspicious keyword appears (case-insensitive)."""
    # Lowercasing once makes substring checks case-insensitive without extra copies.
    lowered_url = url.strip().lower()
    return any(keyword in lowered_url for keyword in SUSPICIOUS_KEYWORDS)


def has_too_many_dots_in_host(url: str) -> bool:
    """Rule 5: Return True if the hostname has more than MAX_HOST_DOTS dots."""
    host = _extract_host(url)
    if not host:
        return False

    # Checking only host.count('.') prevents dots in paths or file names
    # (like /index.html or /v1.2.3) from inflating the host dot count.
    return host.count(".") > MAX_HOST_DOTS


if __name__ == "__main__":
    sample_urls = [
        "https://EXAMPLE.COM:8080/login",
        "192.168.1.1:8080/account",
        "256.300.1.1/verify",
        "http://a.b.c.d.e.example.com/update",
        "user@example.com/secure",
        "https://example.com/" + ("a" * 60),
    ]

    for sample in sample_urls:
        results = {
            "len_gt_75": has_excessive_length(sample),
            "has_at": has_at_symbol(sample),
            "ip_host": has_ip_address_host(sample),
            "keyword": has_suspicious_keyword(sample),
            "dots_gt_4": has_too_many_dots_in_host(sample),
        }
        print(f"{sample} -> {results}")