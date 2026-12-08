"""Objets partagés par toutes les pages."""
from __future__ import annotations

from dataclasses import dataclass

from ..config import Settings, SettingsStore
from ..core.chatflow import ChatFlow
from ..core.pipeline import Pipeline
from ..core.profiles import ProfileBook
from ..core.store import ChatStore


@dataclass
class AppContext:
    settings: Settings
    settings_store: SettingsStore
    store: ChatStore
    flow: ChatFlow
    book: ProfileBook
    pipeline: Pipeline

    def save_settings(self) -> None:
        self.settings_store.save(self.settings)

    @classmethod
    def create(cls) -> "AppContext":
        ss = SettingsStore()
        settings = ss.load()
        store = ChatStore()
        return cls(settings, ss, store, ChatFlow(store), ProfileBook(), Pipeline(settings, store))
