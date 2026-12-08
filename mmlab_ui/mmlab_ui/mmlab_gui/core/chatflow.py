"""Enregistrement des chats : ce que l'historique garde de chaque échange (sans Qt)."""
from __future__ import annotations

from pathlib import Path

from .profiles import Profile
from .store import ChatStore

DEFAULT_TITLE = "Nouveau chat"


def short(text: str, n: int = 42) -> str:
    t = " ".join((text or "").split())
    return t if len(t) <= n else t[: n - 1].rstrip() + "…"


class ChatFlow:
    def __init__(self, store: ChatStore):
        self.store = store

    def ensure_chat(self, chat_id: str | None, mode: str, profile: Profile) -> str:
        if chat_id and self.store.get_chat(chat_id):
            return chat_id
        return self.store.create_chat(mode, profile.id, profile.name, profile.market_label)

    def add_user(self, chat_id: str, text: str, csv_path: str | None, profile: Profile, mode: str) -> None:
        self.store.add_message(chat_id, "user", "text", {"text": text, "csv": Path(csv_path).name if csv_path else None})
        chat = self.store.get_chat(chat_id) or {}
        fields = {"profile_id": profile.id, "profile_name": profile.name, "market": profile.market_label, "mode": mode}
        if chat.get("title") == DEFAULT_TITLE:
            fields["title"] = short(text) if text.strip() else f"Fichier {Path(csv_path).name}" if csv_path else DEFAULT_TITLE
        self.store.update_chat(chat_id, **fields)

    def add_result(self, chat_id: str, result: dict) -> None:
        self.store.add_message(chat_id, "assistant", "result", result)
        headline = (result.get("verdict") or {}).get("headline") or ""
        self.store.update_chat(chat_id, symbol=result.get("symbol", ""), status=headline)

    def add_error(self, chat_id: str, message: str, kind: str, trace: str = "") -> None:
        self.store.add_message(chat_id, "assistant", "error", {"message": message, "kind": kind, "trace": trace})
        self.store.update_chat(chat_id, status="erreur" if kind != "cancel" else "annulé")

    def add_training_chat(self, profile: Profile, result: dict) -> str:
        cid = self.store.create_chat("training", profile.id, profile.name, profile.market_label, f"Entraînement · {result.get('symbol', '')}")
        self.store.add_message(cid, "assistant", "result", result)
        self.store.update_chat(cid, symbol=result.get("symbol", ""), status=str((result.get("result") or {}).get("status", "")))
        return cid
