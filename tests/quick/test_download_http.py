"""Quick tests for seagrid.download.http against a local HTTP server.

The server runs on 127.0.0.1 in a thread, so no external network is used.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import threading
import zipfile
from http import server as http_server

import pytest
import requests

from seagrid.download import AuthenticationError, DownloadError, cache, http

PAYLOAD = b"seagrid test payload " * 1000


class Handler(http_server.BaseHTTPRequestHandler):
    """Serves fixed responses for the paths used in the tests."""

    calls: dict[str, int] = {}

    def log_message(self, *args):  # keep test output quiet
        pass

    def _send(self, code=200, body=b"", headers=None):
        self.send_response(code)
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if "Content-Length" not in (headers or {}):
            self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def do_HEAD(self):
        if self.path == "/nohead.nc":
            self._send(405)
        else:
            self.do_GET()

    def do_GET(self):
        Handler.calls[self.path] = Handler.calls.get(self.path, 0) + 1
        path = self.path.split("?")[0]
        if path in ("/data/file.nc", "/nohead.nc"):
            self._send(200, PAYLOAD, {"Content-Type": "application/x-netcdf"})
        elif path == "/missing.nc":
            self._send(404, b"not found")
        elif path == "/secret.nc":
            self._send(401, b"no")
        elif path == "/login.nc":
            self._send(
                200,
                b"<html><head><title>Earthdata Login</title></head></html>",
                {"Content-Type": "text/html; charset=utf-8"},
            )
        elif path == "/getfile":
            self._send(
                200,
                PAYLOAD,
                {"Content-Disposition": 'attachment; filename="named.nc"'},
            )
        elif path == "/gzipped.nc":
            body = gzip.compress(PAYLOAD)
            self._send(200, body, {"Content-Encoding": "gzip"})
        elif path == "/truncated.nc":
            self.send_response(200)
            self.send_header("Content-Length", str(len(PAYLOAD) * 2))
            self.end_headers()
            self.wfile.write(PAYLOAD)
            self.close_connection = True
        elif path == "/broken.nc":
            self._send(500, b"oops")
        elif path == "/flaky.nc":
            if Handler.calls[self.path] < 3:
                self._send(503, b"busy")
            else:
                self._send(200, PAYLOAD)
        elif path == "/listing/":
            html = (
                b'<html><a href="a.nc">a</a> <a href="b.txt">b</a> '
                b'<a href="/abs/c.nc">c</a> <a href="a.nc">dup</a></html>'
            )
            self._send(200, html, {"Content-Type": "text/html"})
        else:
            self._send(404)


@pytest.fixture(scope="module")
def server():
    srv = http_server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


@pytest.fixture
def session():
    # Fast retries so the flaky-server test takes milliseconds.
    return http.new_session(retries=3, backoff=0.0)


def test_fetch_to_file(server, session, tmp_path):
    out = http.fetch(
        f"{server}/data/file.nc", tmp_path / "sub" / "x.nc", session=session
    )
    assert out == tmp_path / "sub" / "x.nc"
    assert out.read_bytes() == PAYLOAD
    assert not cache.partial(out).exists()


def test_fetch_into_directory_uses_url_name(server, session, tmp_path):
    out = http.fetch(f"{server}/data/file.nc", tmp_path, session=session)
    assert out == tmp_path / "file.nc"


def test_fetch_into_directory_uses_content_disposition(server, session, tmp_path):
    out = http.fetch(f"{server}/getfile?id=1", tmp_path, session=session)
    assert out.name == "named.nc"


def test_fetch_skips_existing_unless_forced(server, session, tmp_path):
    target = tmp_path / "x.nc"
    target.write_bytes(b"old")
    http.fetch(f"{server}/data/file.nc", target, session=session)
    assert target.read_bytes() == b"old"
    http.fetch(f"{server}/data/file.nc", target, session=session, force=True)
    assert target.read_bytes() == PAYLOAD


def test_fetch_404_raises_and_leaves_nothing(server, session, tmp_path):
    with pytest.raises(DownloadError, match="404"):
        http.fetch(f"{server}/missing.nc", tmp_path / "m.nc", session=session)
    assert list(tmp_path.iterdir()) == []


def test_fetch_401_is_authentication_error(server, session, tmp_path):
    with pytest.raises(AuthenticationError):
        http.fetch(f"{server}/secret.nc", tmp_path / "s.nc", session=session)


def test_fetch_login_page_is_authentication_error(server, session, tmp_path):
    with pytest.raises(AuthenticationError, match="login page"):
        http.fetch(f"{server}/login.nc", tmp_path / "l.nc", session=session)
    assert list(tmp_path.iterdir()) == []


def test_fetch_decodes_gzip_transfer_encoding(server, session, tmp_path):
    out = http.fetch(f"{server}/gzipped.nc", tmp_path / "g.nc", session=session)
    assert out.read_bytes() == PAYLOAD


def test_fetch_truncated_transfer_raises(server, session, tmp_path):
    with pytest.raises(DownloadError):
        http.fetch(f"{server}/truncated.nc", tmp_path / "t.nc", session=session)
    assert list(tmp_path.iterdir()) == []


def test_fetch_retries_transient_errors(server, session, tmp_path):
    Handler.calls.pop("/flaky.nc", None)
    out = http.fetch(f"{server}/flaky.nc", tmp_path / "f.nc", session=session)
    assert out.read_bytes() == PAYLOAD
    assert Handler.calls["/flaky.nc"] == 3


def test_fetch_checksum(server, session, tmp_path):
    good = hashlib.sha1(PAYLOAD).hexdigest()
    http.fetch(
        f"{server}/data/file.nc", tmp_path / "a.nc", session=session, checksum=good
    )
    sha256 = "sha256:" + hashlib.sha256(PAYLOAD).hexdigest()
    http.fetch(
        f"{server}/data/file.nc", tmp_path / "b.nc", session=session, checksum=sha256
    )
    with pytest.raises(DownloadError, match="checksum"):
        http.fetch(
            f"{server}/data/file.nc",
            tmp_path / "c.nc",
            session=session,
            checksum="0" * 40,
        )
    assert not (tmp_path / "c.nc").exists()


def test_fetch_connection_error(tmp_path):
    sess = http.new_session(retries=0)
    with pytest.raises(DownloadError, match="could not connect"):
        http.fetch(
            "http://127.0.0.1:9/x.nc", tmp_path / "x.nc", session=sess, timeout=2
        )


def test_remote_exists(server, session):
    assert http.remote_exists(f"{server}/data/file.nc", session=session)
    assert http.remote_exists(f"{server}/nohead.nc", session=session)
    assert not http.remote_exists(f"{server}/missing.nc", session=session)
    assert not http.remote_exists(f"{server}/login.nc", session=session)


def test_remote_exists_server_error_is_not_missing(server, session):
    """Regression: a 5xx (e.g. a throttling 503) was reported as a missing file."""
    with pytest.raises(DownloadError, match="server error"):
        http.remote_exists(f"{server}/broken.nc", session=session)


def test_list_links(server, session):
    links = http.list_links(f"{server}/listing/", r"\.nc$", session=session)
    assert links == [f"{server}/listing/a.nc", f"{server}/abs/c.nc"]
    with pytest.raises(DownloadError):
        http.list_links(f"{server}/missing.nc", session=session)


@pytest.mark.parametrize(
    ("suffix", "compress"), [(".gz", gzip.compress), (".bz2", bz2.compress)]
)
def test_uncompress(tmp_path, suffix, compress):
    packed = tmp_path / f"f.nc{suffix}"
    packed.write_bytes(compress(PAYLOAD))
    out = http.uncompress(packed)
    assert out == tmp_path / "f.nc"
    assert out.read_bytes() == PAYLOAD
    assert not packed.exists()
    assert http.uncompress(out) == out  # not compressed: unchanged


def test_uncompress_corrupt_file(tmp_path):
    bad = tmp_path / "bad.nc.gz"
    bad.write_bytes(b"not gzip")
    with pytest.raises(DownloadError):
        http.uncompress(bad)
    assert not (tmp_path / "bad.nc").exists()


def test_extract_zip(tmp_path):
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("dir/one.nc", PAYLOAD)
        zf.writestr("two.csv", b"a,b")
    files = http.extract_zip(archive, tmp_path / "out")
    assert sorted(p.name for p in files) == ["one.nc", "two.csv"]
    assert (tmp_path / "out" / "dir" / "one.nc").read_bytes() == PAYLOAD
    assert not archive.exists()


def test_extract_zip_refuses_unsafe_paths(tmp_path):
    archive = tmp_path / "evil.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("../escape.txt", b"x")
    with pytest.raises(DownloadError, match="unsafe"):
        http.extract_zip(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_default_session_is_shared():
    assert http.default_session() is http.default_session()
    assert isinstance(http.default_session(), requests.Session)
