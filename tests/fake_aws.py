"""A stand-in for the `aws` command-line tool (its `s3` commands), with a bucket in memory: what a test's uploader or
page server sends, lists, fetches and removes. Each command is kept; `fail` makes the commands starting with given words
fail (e.g. `{"sync"}`, `{"ls"}`)."""
from pathlib import Path
from typing import Dict, List, Optional, Set


class Done:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode, self.stdout, self.stderr = returncode, stdout, stderr


class FakeAws:
    def __init__(self, fail: Optional[Set[str]] = None, broken: Optional[Exception] = None) -> None:
        self.bucket: Dict[str, bytes] = {}  # "s3://b/mac/<world>/saves/step-0002000.npz" -> its bytes
        self.commands: List[List[str]] = []
        self.fail, self.broken = fail or set(), broken

    def put(self, key: str, data: bytes = b"x") -> None:
        self.bucket[key] = data

    def __call__(self, command: List[str], **kwargs) -> Done:
        if self.broken is not None:  # no tool at all
            raise self.broken
        self.commands.append(command)
        if command[2] == "ls" and "--only-show-errors" in command:  # like aws: ls has no such option
            return Done(252, stderr="Unknown options: --only-show-errors")
        words = [w for w in command[2:] if w not in ("--only-show-errors", "--recursive")]
        words = words[:words.index("--profile")] + words[words.index("--profile") + 2:]
        excluded = []
        while "--exclude" in words:
            at = words.index("--exclude")
            excluded.append(words[at + 1].lstrip("*"))
            del words[at:at + 2]
        verb, *rest = words
        if verb in self.fail:
            return Done(1, stderr=f"{verb} failed")
        if verb == "sync" and rest[0].startswith("s3://"):  # down: the bucket's files under the key, to the disk
            prefix, local = rest[0].rstrip("/") + "/", Path(rest[1])
            for key, data in self.bucket.items():
                if key.startswith(prefix):
                    (local / key[len(prefix):]).parent.mkdir(parents=True, exist_ok=True)
                    (local / key[len(prefix):]).write_bytes(data)
            return Done()
        if verb == "sync":
            local, key = Path(rest[0]), rest[1].rstrip("/")
            for path in local.rglob("*"):
                if path.is_file() and not any(path.name.endswith(e) for e in excluded):
                    self.bucket[f"{key}/{path.relative_to(local).as_posix()}"] = path.read_bytes()
            return Done()
        if verb == "cp":
            source, target = rest
            if source.startswith("s3://"):
                if source not in self.bucket:
                    return Done(1, stderr="404")
                Path(target).parent.mkdir(parents=True, exist_ok=True)
                Path(target).write_bytes(self.bucket[source])
            else:
                self.bucket[target] = Path(source).read_bytes()
            return Done()
        if verb == "ls":  # like aws: files and folders ("PRE name/") just under the prefix; exit 1 when none
            prefix = rest[0]
            below = [key[len(prefix):] for key in self.bucket if key.startswith(prefix)]
            folders = sorted({part.split("/")[0] for part in below if "/" in part})
            files = sorted(part for part in below if "/" not in part)
            lines = [f"                           PRE {f}/" for f in folders] + \
                    [f"2026-12-01 10:00:00          1 {f}" for f in files]
            return Done(0 if lines else 1, stdout="\n".join(lines) + "\n" if lines else "")
        if verb == "rm" and "--recursive" not in command:  # one file (like aws: none there is no error)
            self.bucket.pop(rest[0], None)
            return Done()
        if verb == "rm":
            prefix = rest[0].rstrip("/") + "/"
            for key in [k for k in self.bucket if k.startswith(prefix)]:
                del self.bucket[key]
            return Done()
        raise AssertionError(f"the fake aws does not know {command}")
