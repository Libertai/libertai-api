from httpcore import Request, Response
from httpcore._async.http_proxy import AsyncTunnelHTTPConnection
from httpcore._synchronization import AsyncShieldCancellation

_handle_async_request = AsyncTunnelHTTPConnection.handle_async_request


async def _close_on_failed_connect(self: AsyncTunnelHTTPConnection, request: Request) -> Response:
    try:
        return await _handle_async_request(self, request)
    except BaseException:
        # Once connected, the inner connection manages its own lifecycle and may be serving
        # another request: only a tunnel that never came up can be closed here.
        if not self._connected:
            with AsyncShieldCancellation():
                await self.aclose()
        raise


def patch_httpcore_tunnel() -> None:
    """Make every httpcore proxy tunnel in the process release its pool slot when it fails to connect.

    The pool only evicts connections that report themselves closed, and httpcore leaves a tunnel
    active when the TLS handshake following a successful CONNECT fails, times out or is cancelled.
    """
    AsyncTunnelHTTPConnection.handle_async_request = _close_on_failed_connect  # type: ignore[method-assign]
