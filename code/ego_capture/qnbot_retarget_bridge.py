"""Entry point for the separately installed QnBot vendor runtime."""


def _vendor():
    if __package__:
        from . import qnbot_vendor_runtime
    else:
        import qnbot_vendor_runtime
    return qnbot_vendor_runtime


def main():
    return _vendor().main()


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    return getattr(_vendor(), name)


if __name__ == "__main__":
    raise SystemExit(main())
