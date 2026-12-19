"""Store instrumentation shared by memory benchmarks and read-cost tests."""

from langgraph.store.memory import InMemoryStore


class CountingStoreProxy:
    """Wraps InMemoryStore to count get/search calls and scanned items without changing behavior."""

    def __init__(self, inner: InMemoryStore) -> None:
        self._inner = inner
        self.reset_counters()

    def reset_counters(self) -> None:
        self.get_calls = 0
        self.search_calls = 0
        self.scanned_rows = 0
        self.full_history_scans = 0
        self.search_by_bank: dict[str, int] = {}

    def get(self, namespace, key, *args, **kwargs):
        self.get_calls += 1
        return self._inner.get(namespace, key, *args, **kwargs)

    def put(self, namespace, key, value, *args, **kwargs):
        return self._inner.put(namespace, key, value, *args, **kwargs)

    def delete(self, namespace, key, *args, **kwargs):
        return self._inner.delete(namespace, key, *args, **kwargs)

    def search(self, namespace, *args, **kwargs):
        self.search_calls += 1
        bank = namespace[2] if len(namespace) >= 3 else str(namespace)
        self.search_by_bank[bank] = self.search_by_bank.get(bank, 0) + 1
        if bank in {"session_sources", "session_briefs"}:
            self.full_history_scans += 1
        rows = self._inner.search(namespace, *args, **kwargs)
        self.scanned_rows += len(rows)
        return rows

    def list_namespaces(self, *args, **kwargs):
        return self._inner.list_namespaces(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._inner, name)
