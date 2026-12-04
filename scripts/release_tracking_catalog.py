"""Live mapping of available tracking methods from the shared registry."""
from workflow_method_registry import nodes

class _LiveMethods(dict):
    """dict of 02 methods rebuilt whenever the method registry (workflow-methods.json index or workflow-methods/<node>.json) changes (nodes() is mtime-keyed).

    Importers that did `from release_tracking_catalog import TRACKING_30HZ` keep the same object,
    so a newly registered 02 method is visible without restarting the service.
    """

    def __init__(self, build):
        super().__init__()
        self._build = build
        self._catalog = None
        self._refresh()

    def _refresh(self):
        catalog = nodes()
        if catalog is not self._catalog:
            fresh = self._build(catalog)
            dict.clear(self)
            dict.update(self, fresh)
            self._catalog = catalog

    def __getitem__(self, key):
        self._refresh(); return dict.__getitem__(self, key)

    def __contains__(self, key):
        self._refresh(); return dict.__contains__(self, key)

    def __iter__(self):
        self._refresh(); return dict.__iter__(self)

    def __len__(self):
        self._refresh(); return dict.__len__(self)

    def get(self, key, default=None):
        self._refresh(); return dict.get(self, key, default)

    def keys(self):
        self._refresh(); return dict.keys(self)

    def items(self):
        self._refresh(); return dict.items(self)

    def values(self):
        self._refresh(); return dict.values(self)

    def __repr__(self):
        self._refresh(); return dict.__repr__(self)


def _compute_methods(catalog):
    return {method: row for method, row in catalog["tracking"]["methods"].items()
            if (row.get("pointer") or row.get("segPointer")) and "object30" in row.get("outputs", [])
            and row.get("mode") == "compute"}


TRACKING_30HZ = _LiveMethods(lambda catalog: {m: r["pointer"] for m, r in _compute_methods(catalog).items() if r.get("pointer")})
