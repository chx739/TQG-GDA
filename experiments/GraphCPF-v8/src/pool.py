"""Reuse V6's pipe protocol. Even one solver runs in a restricted spawn."""

import os, sys
from transport import BlindLP, child_restrict, run_task, receive
from worker_env import spawn_environment


def child(channel, denied, probe):
    if os.environ.get("MKL_THREADING_LAYER") != "SEQUENTIAL" or "torch" in sys.modules:
        raise RuntimeError("invalid solver runtime")
    with channel:
        child_restrict(denied, probe)
        with open("/dev/zero", "rb", buffering=0) as allowed:
            if allowed.read(1) != bytes(1):
                raise RuntimeError("LP read probe")
        channel.send("ready")
        while (tasks := channel.recv()) is not None:
            channel.send([run_task(task) for task in tasks])


class Pool(BlindLP):
    def __enter__(self):
        saved = os.environ.get("MKL_THREADING_LAYER")
        try:
            os.environ["MKL_THREADING_LAYER"] = "SEQUENTIAL"
            with spawn_environment():
                for _ in range(self.count):
                    parent, end = self.context.Pipe()
                    p = self.context.Process(target=child, args=(end, *self.restrictions))
                    try:
                        p.start()
                    finally:
                        end.close()
                    self.processes.append((p, parent))
            for _, connection in self.processes:
                if receive(connection) != "ready":
                    raise RuntimeError("solver isolation failed")
        except BaseException:
            self.finish(abort=True)
            raise
        finally:
            if saved is None:
                os.environ.pop("MKL_THREADING_LAYER", None)
            else:
                os.environ["MKL_THREADING_LAYER"] = saved
        return self
