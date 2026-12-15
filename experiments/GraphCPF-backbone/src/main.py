import argparse
from flow import *


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["automatic", "verify", "preflight", "bench", "fixture"])
    parser.add_argument("--digest-dir", type=Path)
    parser.add_argument("--snapshot")
    parser.add_argument("--blind-sha256")
    parser.add_argument("--cpu", action="store_true")
    a = parser.parse_args()
    os.umask(0o077)
    require(not a.cpu or a.action == "fixture")
    print(ID, env(), flush=True)
    setup()
    lock = sha(encode(snapshot()))
    print("snapshot", lock, flush=True)
    if a.action == "preflight":
        preflight()
    elif a.action == "bench":
        (ROOT / "results").mkdir(exist_ok=True)
        preflight(True)
    elif a.action == "fixture":
        Flow(a.digest_dir, lock, True, not a.cpu).run()
    else:
        f = Flow(a.digest_dir, a.snapshot)
        if a.action == "verify":
            f.verify(a.blind_sha256)
        else:
            log = ROOT / "logs" / ID / "run.log"
            log.parent.mkdir(exist_ok=True)
            require(log.resolve() == log)
            with log.open("xb") as handle:
                os.dup2(handle.fileno(), 1)
                os.dup2(handle.fileno(), 2)
            start = monotonic()
            print("automatic", ID, env(), lock, flush=True)
            subprocess.run(["nvidia-smi"], check=True)
            inventory()
            require(preflight() == f.ids)
            blind = f.run()
            print("elapsed", monotonic() - start, "exit=0", flush=True)
            os.fsync(1)
            f.archive(blind, log)


if __name__ == "__main__":
    main()
