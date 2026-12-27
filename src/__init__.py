from src.httpcore_tunnel import patch_httpcore_tunnel

# Applied at package level so that every httpx client under src/ is covered, whatever the entrypoint.
patch_httpcore_tunnel()
