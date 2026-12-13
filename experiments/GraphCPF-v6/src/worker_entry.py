"""Python entrypoint that keeps the LP spawn bootstrap free of GPU imports."""

if __name__ == "__main__":
    import sys

    if sys.argv[1:2] in (["benchmark"], ["_source_benchmark"], ["_blind_benchmark"], ["_serial_benchmark"]):
        from benchmark import main
    else:
        from workflow import main

    main()
