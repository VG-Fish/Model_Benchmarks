#!/usr/bin/env python3
"""Incremental build for the Model_Benchmarks environment.

Targets form a small dependency graph, and each one rebuilds only when its
inputs changed since the last successful build (tracked by content hashes in
.build/, not timestamps):

    image  container/model-benchmarks.sif  <- model-benchmarks.def + build args
    venv   .venv                           <- image + pyproject.toml, uv.lock, .python-version
    check  (always runs)                   <- venv; imports the main packages

Usage:
    ./build.py                  build everything that is out of date (image, venv)
    ./build.py venv             build one target and whatever it depends on
    ./build.py check            build, then smoke-test the environment
    ./build.py status           show which targets are up to date and why not
    ./build.py -n               dry run: say what would be rebuilt
    ./build.py -B image         force a rebuild even if up to date
    ./build.py --arg PYTHON_VERSION=3.12.15 image   override a %arguments default
    ./build.py touch image      record the current inputs as built, without building
    ./build.py clean [target]   delete build outputs (default: venv and stamps)

Runs on the host's own python3 (3.9 on rowdy) with only the standard library.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CTR = ROOT / "ctr"
DEF = ROOT / "container" / "model-benchmarks.def"
SIF = ROOT / "container" / "model-benchmarks.sif"
LOG = ROOT / "container" / "build.log"
VENV = ROOT / ".venv"
STAMPS = ROOT / ".build"

CHECK_SCRIPT = """
import importlib
for name in ("torch", "transformers", "vllm", "tensorrt"):
    mod = importlib.import_module(name)
    print(f"  {name:<13}{mod.__version__}")
import torch
gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (login node)"
print(f"  {'gpu':<13}{gpu}")
"""


# --- helpers -----------------------------------------------------------------

def say(msg):
    print(f"build: {msg}", flush=True)


def die(msg):
    print(f"build: error: {msg}", file=sys.stderr)
    sys.exit(1)


def digest(*parts):
    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode())
        h.update(b"\0")
    return h.hexdigest()


def file_bytes(path):
    return path.read_bytes() if path.exists() else b"<missing>"


def def_arguments():
    """Default values from the %arguments section of the .def file."""
    args, inside = {}, False
    for line in DEF.read_text().splitlines():
        stripped = line.strip()
        if stripped.startswith("%"):
            inside = stripped == "%arguments"
        elif inside and "=" in stripped and not stripped.startswith("#"):
            key, value = stripped.split("=", 1)
            args[key.strip()] = value.strip()
    return args


def run(cmd, log=None, label=None):
    say("$ " + (label or " ".join(str(c) for c in cmd)))
    if log is None:
        rc = subprocess.call([str(c) for c in cmd], cwd=ROOT)
    else:
        # Stream to the terminal and the log file at the same time.
        with open(log, "w") as f:
            proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in proc.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = proc.wait()
    if rc != 0:
        die(f"command failed with exit code {rc}" + (f" (full log: {log})" if log else ""))


# --- targets -----------------------------------------------------------------

class Target:
    name = ""
    output = None
    deps = ()

    def inputs(self, ctx):
        """Hash of everything that should trigger a rebuild."""
        raise NotImplementedError

    def build(self, ctx):
        raise NotImplementedError

    def clean(self):
        if self.output is not None and self.output.exists():
            say(f"removing {self.output.relative_to(ROOT)}")
            if self.output.is_dir():
                shutil.rmtree(self.output)
            else:
                self.output.unlink()
        if self.stamp.exists():
            self.stamp.unlink()

    @property
    def stamp(self):
        return STAMPS / f"{self.name}.json"

    def recorded(self):
        try:
            return json.loads(self.stamp.read_text())
        except (OSError, ValueError):
            return None

    def record(self, ctx):
        STAMPS.mkdir(exist_ok=True)
        self.stamp.write_text(json.dumps(
            {"inputs": self.inputs(ctx), "detail": self.describe(ctx)}, indent=2) + "\n")

    def describe(self, ctx):
        return {}

    def why_stale(self, ctx):
        """None if up to date, otherwise a short reason."""
        if self.output is not None and not self.output.exists():
            return f"{self.output.relative_to(ROOT)} does not exist"
        rec = self.recorded()
        if rec is None:
            return "never built by build.py (use `./build.py touch` to adopt an existing build)"
        if rec["inputs"] != self.inputs(ctx):
            old, new = rec.get("detail", {}), self.describe(ctx)
            changed = [k for k in new if old.get(k) != new[k]]
            return "changed: " + (", ".join(changed) if changed else "inputs")
        return None


class Image(Target):
    name = "image"
    output = SIF

    def describe(self, ctx):
        return {
            "model-benchmarks.def": digest(file_bytes(DEF))[:12],
            **{f"arg {k}": v for k, v in sorted(ctx.build_args.items())},
        }

    def inputs(self, ctx):
        return digest(json.dumps(self.describe(ctx), sort_keys=True))

    def build(self, ctx):
        if shutil.which("apptainer") is None:
            die("apptainer not found; build on a machine that has it (e.g. rowdy)")
        # Build to a temporary file so a failed build never replaces a working image.
        tmp = SIF.with_suffix(".sif.tmp")
        cmd = ["apptainer", "build", "--fakeroot", "--force"]
        for key, value in sorted(ctx.overrides.items()):
            cmd += ["--build-arg", f"{key}={value}"]
        run(cmd + [tmp, DEF], log=LOG)
        os.replace(tmp, SIF)


class Venv(Target):
    name = "venv"
    output = VENV
    deps = ("image",)
    files = ("pyproject.toml", "uv.lock", ".python-version")

    def describe(self, ctx):
        detail = {f: digest(file_bytes(ROOT / f))[:12] for f in self.files}
        image = TARGETS["image"].recorded()
        detail["image"] = image["inputs"][:12] if image else "<unbuilt>"
        return detail

    def inputs(self, ctx):
        return digest(json.dumps(self.describe(ctx), sort_keys=True))

    def build(self, ctx):
        run([CTR, "sync"])


class Check(Target):
    name = "check"
    deps = ("venv",)

    def why_stale(self, ctx):
        return "always runs"

    def build(self, ctx):
        run([CTR, "python", "-c", CHECK_SCRIPT], label="ctr python -c <import check>")

    def record(self, ctx):
        pass

    def clean(self):
        pass


TARGETS = {t.name: t for t in (Image(), Venv(), Check())}
DEFAULT = ["venv"]


# --- driver ------------------------------------------------------------------

def plan(names):
    """Targets to consider, dependencies first, each once."""
    order = []

    def visit(name):
        for dep in TARGETS[name].deps:
            visit(dep)
        if name not in order:
            order.append(name)

    for name in names:
        visit(name)
    return order


def cmd_build(ctx, names):
    rebuilt = set()
    for name in plan(names):
        target = TARGETS[name]
        rebuilt_deps = [d for d in target.deps if d in rebuilt]
        if name in ctx.force:
            reason = "forced"
        elif rebuilt_deps:
            reason = f"needs rebuilt {', '.join(rebuilt_deps)}"
        else:
            reason = target.why_stale(ctx)
        if reason is None:
            say(f"{name}: up to date")
            continue
        if ctx.dry_run:
            say(f"{name}: would build ({reason})")
            rebuilt.add(name)
            continue
        say(f"{name}: building ({reason})")
        target.build(ctx)
        target.record(ctx)
        if target.output is not None:
            rebuilt.add(name)
    if not ctx.dry_run:
        say("done" + (f"; rebuilt {', '.join(sorted(rebuilt))}" if rebuilt else ", nothing to do"))


def cmd_status(ctx):
    for name in plan(["image", "venv"]):
        reason = TARGETS[name].why_stale(ctx)
        print(f"  {name:<6} {'up to date' if reason is None else 'STALE: ' + reason}")


def cmd_touch(ctx, names):
    for name in plan(names):
        target = TARGETS[name]
        if target.output is not None and not target.output.exists():
            die(f"cannot touch {name}: {target.output.relative_to(ROOT)} does not exist")
        target.record(ctx)
        say(f"{name}: marked up to date")


def cmd_clean(names):
    for name in names:
        TARGETS[name].clean()


def main():
    parser = argparse.ArgumentParser(
        prog="build.py", description=__doc__.split("\n\n")[0],
        epilog="targets: " + ", ".join(TARGETS) + "; commands: status, touch, clean",
    )
    parser.add_argument("words", nargs="*", metavar="target|command",
                        help="targets to build (default: image venv), or a command")
    parser.add_argument("-B", "--force", action="store_true",
                        help="rebuild the named targets even if they are up to date")
    parser.add_argument("-n", "--dry-run", action="store_true",
                        help="show what would be rebuilt without building")
    parser.add_argument("--arg", action="append", default=[], metavar="KEY=VALUE",
                        help="override a %%arguments default in the .def file (repeatable)")
    ns = parser.parse_args()

    words = ns.words or DEFAULT
    command = words[0] if words[0] in ("status", "touch", "clean") else "build"
    names = words[1:] if command != "build" else words
    for name in names:
        if name not in TARGETS:
            parser.error(f"unknown target '{name}' (targets: {', '.join(TARGETS)})")

    defaults = def_arguments()
    overrides = {}
    for item in ns.arg:
        key, sep, value = item.partition("=")
        if not sep:
            parser.error(f"--arg expects KEY=VALUE, got '{item}'")
        if key not in defaults:
            parser.error(f"--arg {key}: not in %arguments of {DEF.name} ({', '.join(defaults)})")
        overrides[key] = value

    ctx = argparse.Namespace(
        build_args={**defaults, **overrides}, overrides=overrides, dry_run=ns.dry_run,
        force=set(names) if ns.force else set(),
    )

    if command == "status":
        cmd_status(ctx)
    elif command == "touch":
        cmd_touch(ctx, names or ["image", "venv"])
    elif command == "clean":
        cmd_clean(names or ["venv"])
    else:
        cmd_build(ctx, names)


if __name__ == "__main__":
    main()
