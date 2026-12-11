import json
from typing import ClassVar

import httpx

from src import tee
from src.config import config
from src.cryptography import create_signed_payload
from src.logger import setup_logger
from src.redis_client import get_redis, k
from src.ssl_trust import SSL_CONTEXT

logger = setup_logger(__name__)

# Snapshot shape: {"keys": [...], "invalid_keys": {key: {"reason", "message"}},
# "tiers": {key: tier}}
REDIS_KEY = k("api_keys")
# Transitional key from the list→dict shape migration; deleted on each refresh so no
# stale copy lingers. Constant + delete can go once no deployment has ever written it.
REDIS_KEY_V2 = k("api_keys_v2")

# Boxes sit behind a forward proxy; keepalive_expiry must outlast the push interval to reuse tunnels.
limits = httpx.Limits(max_connections=64, max_keepalive_connections=32, keepalive_expiry=300.0)
client = httpx.AsyncClient(timeout=30.0, verify=SSL_CONTEXT, limits=limits)


async def close_http_client() -> None:
    await client.aclose()


async def get_active_keys() -> tuple[set[str], dict[str, dict], dict[str, str]] | None:
    try:
        response = await client.get(
            f"{config.BACKEND_API_URL}/api-keys/admin/list",
            headers={"x-admin-token": config.BACKEND_SECRET_TOKEN},
            timeout=120.0,
        )
        if response.status_code == 200:
            data = response.json()
            # invalid_keys entries ({reason, message}) are trusted server-side data,
            # stored/served as-is; consumers read them with .get() fallbacks.
            return (
                set(data.get("keys") or []),
                dict(data.get("invalid_keys") or {}),
                dict(data.get("tiers") or {}),
            )
        logger.error(f"Error fetching accounts: {response.status_code}")
        return None
    except Exception as e:
        logger.error(f"Exception fetching accounts {e!s}", exc_info=True)
        return None


def parse_snapshot(raw: str) -> tuple[set[str], dict[str, dict], dict[str, str]]:
    """Accepts all snapshot shapes: dict (with or without tiers), plus the
    legacy JSON list a previous-release leader may still write during a
    rolling deploy."""
    data = json.loads(raw)
    if isinstance(data, dict):
        return (
            set(data.get("keys") or []),
            dict(data.get("invalid_keys") or {}),
            dict(data.get("tiers") or {}),
        )
    return set(data), {}, {}


class KeysManager:
    _instance = None
    keys: ClassVar[set[str]] = set()
    # key -> {"reason": str, "message": str} for real-but-unusable keys (limits/credits/disabled)
    invalid_keys: ClassVar[dict[str, dict]] = {}
    # key -> tier ("free", "go", "plus", ...). Metadata only — the gate in proxy.py
    # treats anything other than an explicit "free" (compared case-insensitively;
    # paid tier or missing entry) as ungated, so sync skew fails open rather than
    # over-sheds.
    tiers: ClassVar[dict[str, str]] = {}

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super().__new__(cls, *args, **kwargs)
        return cls._instance

    def key_exists(self, key):
        return key in self.keys

    def key_invalid_info(self, key: str) -> dict | None:
        return self.invalid_keys.get(key)

    def tier(self, key: str) -> str | None:
        return self.tiers.get(key)

    async def refresh_keys(self):
        """Leader-only: fetch authoritative keys and publish to Redis."""
        fetched = await get_active_keys()
        if fetched is not None:
            new_keys, new_invalid, new_tiers = fetched
            self.keys = new_keys
            self.invalid_keys = new_invalid
            self.tiers = new_tiers
            try:
                redis = get_redis()
                async with redis.pipeline(transaction=True) as pipe:
                    pipe.set(
                        REDIS_KEY,
                        json.dumps({"keys": sorted(new_keys), "invalid_keys": new_invalid, "tiers": new_tiers}),
                    )
                    pipe.delete(REDIS_KEY_V2)
                    await pipe.execute()
            except Exception as e:
                logger.error(f"Failed to publish keys to Redis: {e}", exc_info=True)
        # Also distribute keys to client servers
        await distribute_keys_to_clients()

    async def sync_from_redis(self):
        """All replicas: refresh local snapshot from Redis.

        A missing key means "leader hasn't published yet" → keep current cache.
        An empty list means "authoritatively empty" → clear local cache.
        """
        try:
            raw = await get_redis().get(REDIS_KEY)
            if raw is None:
                return
            self.keys, self.invalid_keys, self.tiers = parse_snapshot(raw)
        except Exception as e:
            logger.error(f"Failed to sync keys from Redis: {e}", exc_info=True)


# vLLM priority (lower runs first) for requests still waiting in a box's queue. 0 is
# vLLM's default and what a request gets when its endpoint drops the field (vLLM's
# Anthropic /v1/messages does), so it is the subscriber level: untagged traffic never
# jumps ahead of payg nor falls behind free.
PRIORITY_PAYG = -1
PRIORITY_FREE = 1


def key_priorities(keys: set[str], tiers: dict[str, str]) -> dict[str, int]:
    """Non-default priorities for usable keys; keys absent from the result run at 0."""
    priorities: dict[str, int] = {}
    for key in keys:
        tier = str(tiers.get(key) or "").lower()
        if tier == "payg":
            priorities[key] = PRIORITY_PAYG
        elif tier == "free":
            priorities[key] = PRIORITY_FREE
    if config.X402_API_KEY:
        priorities[config.X402_API_KEY] = PRIORITY_PAYG
    return priorities


async def distribute_keys_to_clients():
    """
    Distribute encrypted API keys to all client servers configured in MODELS.
    """
    servers = {server for servers in config.MODELS.values() for server in servers}

    keys_manager = KeysManager()
    keys_list = list(keys_manager.keys)

    try:
        # Old boxes read only "keys" from the decrypted payload; extra fields are ignored.
        # Boxes get priorities, never tiers.
        signed_payload = create_signed_payload(
            {
                "keys": keys_list,
                "invalid_keys": keys_manager.invalid_keys,
                "priorities": key_priorities(keys_manager.keys, keys_manager.tiers),
            },
            config.PRIVATE_KEY,
        )
        payload = {"encrypted_payload": signed_payload}

        for server in sorted(servers):
            try:
                # A tee:// server is proved before anything is sent to it. The
                # payload is signed but not encrypted, so an unverified peer
                # would be handed the key list in cleartext.
                base, http = await tee.target(server, client)
                endpoint = f"{base}/libertai/api-keys"
                response = await http.post(endpoint, json=payload)
                if response.status_code != 200:
                    logger.error(f"Error sending keys to {endpoint}: {response.status_code} - {response.text}")
            except (httpx.ConnectTimeout, httpx.ConnectError, httpx.TimeoutException, httpx.ProxyError) as e:
                # Transient: upstream box slow/unreachable — other endpoints still get their keys.
                # For an enclave this is also what a reboot looks like, so drop
                # what was proved and verify again next round.
                await tee.invalidate(server)
                logger.warning(f"Could not send keys to {server}: {type(e).__name__}: {e}")
            except Exception as e:
                await tee.invalidate(server)
                logger.error(f"Exception sending keys to {server}: {e}", exc_info=True)

    except Exception as e:
        logger.error(f"Error creating signed payload: {e}", exc_info=True)
