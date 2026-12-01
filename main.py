from aquaguard.tracking import run_tracking


def main() -> None:
    try:
        run_tracking()
    except FileNotFoundError as exc:
        print(f"\n[FILE ERROR]\n{exc}")
    except Exception as exc:
        print(f"\n[ERROR] {type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
