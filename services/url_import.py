"""
D5 Import from a link (PRD D5, TRD §6 D5): a web page or PDF link becomes a document like an uploaded file.

The server fetches a URL the visitor chose, so the fetch is the classic SSRF surface. Guard:
  * http / https only, ports 80 and 443 only (no 22, 6379, ...);
  * the host is resolved here and EVERY address must be public: private, loopback, link-local (cloud metadata at
    169.254.169.254), carrier-grade NAT, multicast, reserved and unspecified ranges are refused, IPv4 and IPv6,
    including IPv4-mapped IPv6 and odd IPv4 spellings (2130706433, 0x7f.1, 127.1) that resolve to them;
  * the connection goes to the address that was checked (TLS still verifies the real host name through SNI),
    so DNS can't be switched between the check and the request (rebinding);
  * redirects are followed by hand, at most 3, and each hop is checked the same way;
  * 10 s timeout, 20 MB cap (counted while streaming), content types: HTML, plain text, PDF.
HTML pages are reduced to their main text with trafilatura (navigation, cookie banners, footers dropped). Fetched
text is untrusted like any upload: the usual ingestion, injection fencing and output guard apply.
"""

from __future__ import annotations

import ipaddress
import os
import re
import socket
from dataclasses import dataclass
from urllib.parse import urljoin, urlsplit

import httpx

TIMEOUT = 10.0
MAX_BYTES = 20 * 1024 * 1024
MAX_REDIRECTS = 3
PORTS = {"http": 80, "https": 443}

# Sites like Wikipedia refuse automated clients without contact information (403): reuse the contact User-Agent
# configured for the web lookup (WIKIPEDIA_USER_AGENT, approved: the public repo URL) when there is one.
USER_AGENT = os.getenv("FETCH_USER_AGENT") or os.getenv("WIKIPEDIA_USER_AGENT") or "Mozilla/5.0 (compatible; DocuMind/2.0; document import)"
_CGNAT = ipaddress.ip_network("100.64.0.0/10")


class ImportRefused(ValueError):
    """The URL can't be imported; the message is safe to show to the user."""


@dataclass
class Fetched:
    url: str              # final URL after redirects
    content_type: str     # html | text | pdf
    body: bytes


def _public(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        return False
    return ip.is_global and not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_multicast
                                 or ip.is_reserved or ip.is_unspecified)


def check(url: str) -> tuple[str, int, str, str]:
    """Validate a URL. Returns (scheme, port, host, the public IP to connect to) or raises ImportRefused."""
    parts = urlsplit(url.strip())
    scheme = (parts.scheme or "").lower()
    if scheme not in PORTS:
        raise ImportRefused("Only http and https links can be imported.")
    host = parts.hostname
    if not host:
        raise ImportRefused("That link has no host name.")
    if parts.username or parts.password:
        raise ImportRefused("Links with a user name or password can't be imported.")
    port = parts.port or PORTS[scheme]
    if port != PORTS[scheme]:
        raise ImportRefused("Only links on the standard web ports (80 and 443) can be imported.")
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (socket.gaierror, UnicodeError) as e:
        raise ImportRefused("That site couldn't be found.") from e
    ips = {ipaddress.ip_address(i[4][0].split("%")[0]) for i in infos}
    if not ips or not all(_public(ip) for ip in ips):
        # Any private answer refuses the host: a name resolving to both is a rebinding attempt.
        raise ImportRefused("Links to private, local or internal addresses can't be imported.")
    ip = sorted(ips, key=lambda a: a.version)[0]                 # IPv4 first when both exist
    return scheme, port, host, str(ip)


def fetch(url: str) -> Fetched:
    """Fetch a public URL with the SSRF guard (see the module docstring)."""
    current = url.strip()
    for _ in range(MAX_REDIRECTS + 1):
        scheme, port, host, ip = check(current)
        parts = urlsplit(current)
        target_host = f"[{ip}]" if ":" in ip else ip
        path = parts.path or "/"
        pinned = f"{scheme}://{target_host}:{port}{path}" + (f"?{parts.query}" if parts.query else "")
        headers = {"Host": host if port == PORTS[scheme] else f"{host}:{port}", "User-Agent": USER_AGENT,
                   "Accept": "text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9,*/*;q=0.1"}
        with httpx.Client(timeout=TIMEOUT, follow_redirects=False, trust_env=False) as client:
            req = client.build_request("GET", pinned, headers=headers, extensions={"sni_hostname": host})
            resp = client.send(req, stream=True)
            try:
                if resp.status_code in (301, 302, 303, 307, 308):
                    loc = resp.headers.get("location")
                    if not loc:
                        raise ImportRefused("The site redirected without saying where to.")
                    current = urljoin(current, loc)
                    continue
                if resp.status_code >= 400:
                    raise ImportRefused(f"The site answered with an error ({resp.status_code}).")
                kind = _kind(resp.headers.get("content-type", ""), path)
                body = bytearray()
                for chunk in resp.iter_bytes():
                    body += chunk
                    if len(body) > MAX_BYTES:
                        raise ImportRefused("That page is larger than 20 MB.")
                return Fetched(url=current, content_type=kind, body=bytes(body))
            finally:
                resp.close()
    raise ImportRefused("The link redirected too many times.")


def _kind(content_type: str, path: str) -> str:
    ct = content_type.split(";")[0].strip().lower()
    if ct in ("text/html", "application/xhtml+xml"):
        return "html"
    if ct == "application/pdf" or (ct in ("application/octet-stream", "") and path.lower().endswith(".pdf")):
        return "pdf"
    if ct in ("text/plain", "text/markdown"):
        return "text"
    raise ImportRefused("Only web pages, plain text and PDF links can be imported.")


# Standard site banners that main-text extraction keeps on short pages. The U.S. Web Design System ".gov" banner
# is the same text on nearly every US government site (it leaked on nist.gov in evals/url_import).
_BANNER_LINES = re.compile(
    r"^\s*(An official website of the United States government|Here[’']s how you know|Official websites use \.gov|"
    r"A \.gov website belongs to an official government organization in the United States\.?|"
    r"Secure \.gov websites use HTTPS|A lock \(|\) or https:// means you[’']ve safely connected to the \.gov website\..*)\s*$",
    re.I,
)


def strip_banners(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not _BANNER_LINES.match(line))


def extract(fetched: Fetched) -> tuple[str, str]:
    """(title, main text) for HTML / text. Raises ImportRefused when nothing readable is left."""
    if fetched.content_type == "text":
        text = fetched.body.decode("utf-8", errors="replace")
        title = text.strip().splitlines()[0][:120] if text.strip() else ""
    else:
        import trafilatura

        html = fetched.body.decode("utf-8", errors="replace")
        text = trafilatura.extract(html, url=fetched.url, include_comments=False, include_tables=True,
                                   favor_precision=True, output_format="txt") or ""
        meta = trafilatura.extract_metadata(html, default_url=fetched.url)
        title = (meta.title if meta and meta.title else "") or ""
        text = strip_banners(text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if len(text.split()) < 30:
        raise ImportRefused("No readable article text was found on that page (it may need JavaScript or a login).")
    if not title:
        title = urlsplit(fetched.url).hostname or "Imported page"
    return title.strip(), text


def filename_for(title: str, ext: str) -> str:
    safe = re.sub(r"\s+", " ", re.sub(r"[^\w\s.,()-]+", "", title)).strip()[:90] or "Imported page"
    return f"{safe}.{ext}"
