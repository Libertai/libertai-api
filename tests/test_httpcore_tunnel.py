import asyncio
import datetime
import ipaddress
import ssl
from collections.abc import Awaitable, Callable

import anyio
import httpx
import pytest
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import NameOID

import src  # noqa: F401
from cryptography import x509

MAX_CONNECTIONS = 2
ATTEMPTS = MAX_CONNECTIONS + 2

Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


async def _listen(handler: Handler, ssl_context: ssl.SSLContext | None = None) -> int:
    server = await asyncio.start_server(handler, "127.0.0.1", 0, ssl=ssl_context)
    return server.sockets[0].getsockname()[1]


async def _plaintext_target(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    await reader.read(64)
    writer.write(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n")
    await writer.drain()
    writer.close()


async def _healthy_target(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
    while await reader.readline():
        while await reader.readline() not in (b"\r\n", b""):
            pass
        writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
        await writer.drain()
    writer.close()


class _SilentTarget:
    """Accepts the ClientHello and never answers it."""

    def __init__(self) -> None:
        self.handshake_started = asyncio.Event()

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await reader.read(64)
        self.handshake_started.set()
        await reader.read()
        writer.close()


class _ConnectProxy:
    def __init__(self) -> None:
        self.connects: list[int] = []

    async def __call__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        method, authority, _ = (await reader.readline()).split()
        assert method == b"CONNECT"
        while await reader.readline() not in (b"\r\n", b""):
            pass
        port = int(authority.rsplit(b":", 1)[1])
        self.connects.append(port)
        target_reader, target_writer = await asyncio.open_connection("127.0.0.1", port)
        writer.write(b"HTTP/1.1 200 OK\r\n\r\n")
        await asyncio.gather(self._pipe(reader, target_writer), self._pipe(target_reader, writer))

    @staticmethod
    async def _pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while data := await reader.read(65536):
                writer.write(data)
                await writer.drain()
        except ConnectionError:
            pass
        finally:
            writer.close()


@pytest.fixture
def proxy_env(monkeypatch):
    for name in ("http_proxy", "https_proxy", "all_proxy", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    return lambda port: monkeypatch.setenv("HTTPS_PROXY", f"http://127.0.0.1:{port}")


@pytest.fixture(scope="module")
def tls_contexts(tmp_path_factory) -> tuple[ssl.SSLContext, ssl.SSLContext]:
    """(server, client) contexts for a self-signed 127.0.0.1 certificate."""
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "127.0.0.1")])
    now = datetime.datetime.now(datetime.UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(name)
        .issuer_name(name)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=1))
        .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]), False)
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), True)
        .sign(key, hashes.SHA256())
    )
    pem = tmp_path_factory.mktemp("tls") / "server.pem"
    pem.write_bytes(
        key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        + cert.public_bytes(serialization.Encoding.PEM)
    )
    server_context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
    server_context.load_cert_chain(pem)
    return server_context, ssl.create_default_context(cafile=str(pem))


def _client(verify: ssl.SSLContext, connect_timeout: float = 5.0) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        verify=verify,
        timeout=httpx.Timeout(5.0, connect=connect_timeout, pool=0.5),
        limits=httpx.Limits(max_connections=MAX_CONNECTIONS),
    )


def _pool_connections(client: httpx.AsyncClient) -> list:
    (transport,) = client._mounts.values()
    return transport._pool.connections


def test_failed_tls_handshake_behind_proxy_releases_pool_slot(proxy_env, tls_contexts):
    server_context, client_context = tls_contexts

    async def run() -> None:
        proxy = _ConnectProxy()
        proxy_env(await _listen(proxy))
        broken = await _listen(_plaintext_target)
        healthy = await _listen(_healthy_target, server_context)

        async with _client(client_context) as client:
            for _ in range(ATTEMPTS):
                with pytest.raises(httpx.ConnectError):
                    await client.get(f"https://127.0.0.1:{broken}/")
            assert _pool_connections(client) == []

            for _ in range(2):
                assert (await client.get(f"https://127.0.0.1:{healthy}/")).text == "ok"
            assert len(_pool_connections(client)) == 1

        # A single CONNECT for both healthy requests: the tunnel is reused.
        assert proxy.connects == [broken] * ATTEMPTS + [healthy]

    asyncio.run(run())


def test_timed_out_tls_handshake_behind_proxy_releases_pool_slot(proxy_env, tls_contexts):
    async def run() -> None:
        proxy_env(await _listen(_ConnectProxy()))
        silent = await _listen(_SilentTarget())

        async with _client(tls_contexts[1], connect_timeout=0.1) as client:
            for _ in range(ATTEMPTS):
                with pytest.raises(httpx.ConnectTimeout):
                    await client.get(f"https://127.0.0.1:{silent}/")
            assert _pool_connections(client) == []

    asyncio.run(run())


async def _cancel_task(client: httpx.AsyncClient, url: str, started: asyncio.Event) -> None:
    task = asyncio.create_task(client.get(url))
    await asyncio.wait_for(started.wait(), 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def _cancel_scope(client: httpx.AsyncClient, url: str, started: asyncio.Event) -> None:
    async with anyio.create_task_group() as task_group:
        task_group.start_soon(client.get, url)
        await asyncio.wait_for(started.wait(), 5)
        task_group.cancel_scope.cancel()


@pytest.mark.parametrize("cancel", [_cancel_task, _cancel_scope])
def test_cancelled_tls_handshake_behind_proxy_releases_pool_slot(proxy_env, tls_contexts, cancel):
    async def run() -> None:
        proxy_env(await _listen(_ConnectProxy()))
        target = _SilentTarget()
        silent = await _listen(target)

        async with _client(tls_contexts[1]) as client:
            for _ in range(ATTEMPTS):
                target.handshake_started.clear()
                await cancel(client, f"https://127.0.0.1:{silent}/", target.handshake_started)
            assert _pool_connections(client) == []

    asyncio.run(run())
