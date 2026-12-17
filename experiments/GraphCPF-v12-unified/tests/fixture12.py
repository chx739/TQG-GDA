"""Self-contained public dispatcher replay, using exact pinned files."""

from runtime12 import *


def clone(folder):
    repo = folder / "repository"
    root = repo / "experiments" / ROOT.name
    code = snapshot()
    for base, dest, files in [(ROOT, root, code), (REPO, repo, C["pins"])]:
        for key, h in files.items():
            path = dest / key
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                publish(path, get(base / key, h))
            get(path, h)
    publish(root / "README.md", get(ROOT / "README.md"))
    publish(repo / ".synthetic-v12-unified", encode(dict(dataset=ID, snapshot=sha(encode(code)))))
    return root


def command(root, *args, success=True):
    env = dict(os.environ)
    env.pop("GRAPHCPF_PLAN", None)
    result = subprocess.run(
        ["bash", *map(str, args)],
        cwd=root,
        env=env,
        text=True,
        stderr=subprocess.STDOUT,
        stdout=subprocess.PIPE,
    )
    print(result.stdout, flush=True)
    if success:
        result.check_returncode()
    else:
        assert result.returncode != 0 and "validated before evaluation" not in result.stdout
    return result.stdout


def fixture(folder, flip=None):
    root = clone(folder)
    receipt = folder / "external"
    log = root / "logs" / ID / "run.log"
    print("fixture", root, flush=True)
    try:
        command(
            root,
            "scripts/pipeline.sh",
            "fixture",
            "--digest-dir",
            receipt,
            *([] if flip is None else ["--flip", flip])
        )
    finally:
        if log.exists():
            print(log.read_text(), flush=True)
    archive = read(root / "reports" / ID / "archive.json")
    review = folder / "review.json"
    publish(
        review,
        encode(
            {
                ID: dict(
                    digest_dir=str(receipt),
                    snapshot=archive["snapshot"],
                    blind_sha256=archive["blind_sha256"],
                )
            }
        ),
    )
    return root, review


def reopen(root, review, success=True):
    return command(
        root, "scripts/run.sh", "verify", "--dataset", ID, "--review", review, success=success
    )


from functools import lru_cache


@lru_cache(None)
def sealed(base):
    path = base / "closure"
    path.mkdir()
    return fixture(path)
