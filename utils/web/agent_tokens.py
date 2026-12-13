"""
Access tokens for the chat's Claude Code (see chat_agent.py): made by the server for one chat, kept in MEMORY ONLY
(never on disk, gone when the server stops or after 12 hours), limited to one workspace. A token is not a session (no
cookie, no X-Jelibox) and can only use /api/agent/..., never users, training, deleting or the settings.
"""
import hashlib
import secrets
import threading
import time

PREFIX = "jb_"


def _digest(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class AgentTokens:
    def __init__(self):
        self._lock = threading.RLock()
        self._tokens = {}                   # digest -> (record, expires)

    def internal(self, name, workspaces, write=True, lifetime=12 * 3600):
        token = PREFIX + secrets.token_urlsafe(32)
        rec = {"id": "chat", "name": name, "workspaces": sorted(workspaces), "write": bool(write), "created": int(time.time())}
        with self._lock:
            self._tokens[_digest(token)] = (rec, time.time() + lifetime)
        return token

    def forget(self, token):
        with self._lock:
            self._tokens.pop(_digest(token), None)

    def verify(self, token):
        """The record of a valid token, else None."""
        if not isinstance(token, str) or not token.startswith(PREFIX):
            return None
        digest = _digest(token)
        with self._lock:
            found = self._tokens.get(digest)
            if found is None:
                return None
            if found[1] <= time.time():
                del self._tokens[digest]
                return None
            return dict(found[0])

    @staticmethod
    def allows(record, workspace):
        return "*" in record["workspaces"] or workspace in record["workspaces"]
