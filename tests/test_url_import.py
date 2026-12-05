"""D5 import from a link: the SSRF guard (DNS mocked), the pinned fetch (HTTP mocked), extraction and the endpoint."""

import socket
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from main import app
from models.database import init_db
from services import url_import as U

init_db()
H = {"X-Client-Id": "import-client"}


@pytest.fixture
def dns(monkeypatch):
    """Map host names to the addresses getaddrinfo returns."""
    table = {}

    def fake(host, port, *a, **k):
        if host not in table:
            raise socket.gaierror("unknown")
        return [(socket.AF_INET6 if ":" in ip else socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, port)) for ip in table[host]]
    monkeypatch.setattr(U.socket, "getaddrinfo", fake)
    return table


@pytest.mark.parametrize("ips", [["127.0.0.1"], ["10.1.2.3"], ["192.168.0.10"], ["172.16.5.5"], ["169.254.169.254"],
                                 ["100.64.0.1"], ["0.0.0.0"], ["::1"], ["fe80::1"], ["fc00::1"], ["::ffff:127.0.0.1"],
                                 ["224.0.0.1"], ["93.184.216.34", "10.0.0.1"]])
def test_private_local_and_mixed_answers_are_refused(dns, ips):
    dns["evil.example"] = ips
    with pytest.raises(U.ImportRefused, match="private, local or internal"):
        U.check("https://evil.example/page")


def test_odd_ipv4_spellings_are_refused_where_they_resolve(dns):
    dns["2130706433"] = ["127.0.0.1"]                  # what Linux resolves 'http://2130706433/' to
    with pytest.raises(U.ImportRefused):
        U.check("http://2130706433/")


@pytest.mark.parametrize("url,msg", [("file:///etc/passwd", "http and https"), ("gopher://x/", "http and https"),
                                     ("ftp://example.com/f", "http and https"), ("https://example.com:8443/", "standard web ports"),
                                     ("http://user:pw@example.com/", "user name or password"), ("https:///nohost", "no host")])
def test_schemes_ports_and_credentials_are_refused(url, msg):
    with pytest.raises(U.ImportRefused, match=msg):
        U.check(url)


def test_a_public_host_is_allowed_and_pinned(dns):
    dns["good.example"] = ["93.184.216.34"]
    assert U.check("https://good.example/a?b=1") == ("https", 443, "good.example", "93.184.216.34")


@pytest.fixture
def http(monkeypatch, dns):
    """Route the fetcher's requests to a handler; record what it sent."""
    seen = []
    handlers = {}
    real = httpx.Client

    def handler(request):
        seen.append(request)
        return handlers["fn"](request)
    monkeypatch.setattr(U.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    dns["good.example"] = ["93.184.216.34"]
    return handlers, seen


HTML = ("<html><head><title>Hysteresis explained</title></head><body><nav>Home | About | Sign in</nav><article>"
        "<h1>Hysteresis explained</h1><p>" + "Hysteresis is the dependence of the state of a system on its history. " * 8 +
        "</p></article><footer>Cookies on this site</footer></body></html>")


def test_the_fetch_connects_to_the_checked_address_with_the_real_host_name(http):
    handlers, seen = http
    handlers["fn"] = lambda r: httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=HTML.encode())
    f = U.fetch("https://good.example/page")
    assert f.content_type == "html" and f.url == "https://good.example/page"
    req = seen[0]
    assert req.url.host == "93.184.216.34" and req.headers["host"] == "good.example"
    assert req.extensions.get("sni_hostname") == "good.example"          # TLS still checks the real name
    title, text = U.extract(f)
    assert title == "Hysteresis explained" and "dependence of the state" in text and "Sign in" not in text


def test_a_redirect_to_an_internal_host_is_refused(http, dns):
    handlers, seen = http
    dns["internal.example"] = ["10.0.0.7"]
    handlers["fn"] = lambda r: httpx.Response(302, headers={"location": "http://internal.example/admin"})
    with pytest.raises(U.ImportRefused, match="private, local or internal"):
        U.fetch("https://good.example/go")
    assert len(seen) == 1                                 # the internal host was never contacted


def test_redirect_loops_stop(http):
    handlers, _ = http
    handlers["fn"] = lambda r: httpx.Response(301, headers={"location": "/again"})
    with pytest.raises(U.ImportRefused, match="redirected too many times"):
        U.fetch("https://good.example/loop")


def test_oversized_wrong_type_and_errors_are_refused(http, monkeypatch):
    handlers, _ = http
    monkeypatch.setattr(U, "MAX_BYTES", 1000)
    handlers["fn"] = lambda r: httpx.Response(200, headers={"content-type": "text/html"}, content=b"x" * 5000)
    with pytest.raises(U.ImportRefused, match="larger than"):
        U.fetch("https://good.example/big")
    handlers["fn"] = lambda r: httpx.Response(200, headers={"content-type": "image/png"}, content=b"\x89PNG")
    with pytest.raises(U.ImportRefused, match="web pages, plain text and PDF"):
        U.fetch("https://good.example/pic")
    handlers["fn"] = lambda r: httpx.Response(404)
    with pytest.raises(U.ImportRefused, match="error \\(404\\)"):
        U.fetch("https://good.example/missing")


def test_the_us_gov_banner_is_stripped_and_empty_pages_are_refused():
    banner = ("An official website of the United States government\nHere’s how you know\nOfficial websites use .gov\n"
              "Secure .gov websites use HTTPS\nCybersecurity Framework\nHelping organizations manage risk.")
    assert U.strip_banners(banner) == "Cybersecurity Framework\nHelping organizations manage risk."
    with pytest.raises(U.ImportRefused, match="No readable article text"):
        U.extract(U.Fetched("https://x.example/", "html", b"<html><body><p>Too short.</p></body></html>"))


def test_importing_a_page_makes_a_cited_document(monkeypatch):
    page = U.Fetched("https://good.example/article", "html", HTML.encode())
    monkeypatch.setattr(U, "fetch", lambda url: page)
    c = TestClient(app)
    r = c.post("/api/documents/import-url", json={"url": "https://good.example/article"}, headers=H)
    assert r.status_code == 200, r.text
    doc_id = r.json()["id"]
    doc = next(d for d in c.get("/api/documents/", headers=H).json() if d["id"] == doc_id)
    assert doc["status"] == "indexed" and doc["filename"] == "Hysteresis explained.txt"
    assert doc["source_url"] == "https://good.example/article" and doc["file_type"] == "txt"
    text = c.get(f"/api/documents/{doc_id}/pages/1/text", headers=H).json()["text"]
    assert "dependence of the state of a system" in text


def test_a_refused_link_says_why(monkeypatch):
    def refuse(url):
        raise U.ImportRefused("Links to private, local or internal addresses can't be imported.")
    monkeypatch.setattr(U, "fetch", refuse)
    r = TestClient(app).post("/api/documents/import-url", json={"url": "http://10.0.0.1/"}, headers={"X-Client-Id": f"i-{uuid.uuid4()}"})
    assert r.status_code == 400 and "private, local or internal" in r.json()["detail"]
