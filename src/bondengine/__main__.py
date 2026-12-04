"""CLI entry point for `python -m bondengine`."""

from bondengine import __version__


def main() -> None:
    """Run the bond pricing engine demonstration."""
    print(f"bondengine v{__version__} — Phase 0 skeleton ready.")


if __name__ == "__main__":
    main()
