"""Freshness of the derived files of the annotation study. Every step that writes a file calls `record`, which stores in round4/all/provenance.json the hashes of the files and of the code it was made from, the models, and the versions of the libraries it ran with.
`python -m annotations.fresh` recomputes the hashes and prints, for every recorded file, whether it is fresh or what changed since it was made (an input or the code changed, a library has another version, the file is missing)."""
import hashlib
import importlib.metadata as md
import json
import os
import time

from annotations.settings import HERE

FOLDER, PATH = f"{HERE}/round4/all", f"{HERE}/round4/all/provenance.json"
ROOT         = os.path.dirname(HERE)
LIBRARIES    = ("numpy", "scipy", "regex", "pandas", "openai", "transformers")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:10]


def absolute(path):
    return path if os.path.isabs(path) else f"{ROOT}/{path}"


def versions():
    return {name: md.version(name) for name in LIBRARIES}


def read():
    return json.load(open(PATH)) if os.path.exists(PATH) else {}


def record(output, inputs, code, models=None):
    # output, inputs and code are paths (relative ones are from the repository root); models is {role: model id}, and may include the version of a server library
    state = read()
    state[os.path.relpath(absolute(output), ROOT)] = {"inputs": {os.path.relpath(absolute(p), ROOT): sha(absolute(p)) for p in inputs}, "code": {os.path.relpath(absolute(p), ROOT): sha(absolute(p)) for p in code},
                                                     "models": models or {}, "libraries": versions(), "output": sha(absolute(output)), "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    json.dump(state, open(PATH, "w"), indent=1)


def stale(entry, output):
    # what changed since `output` was recorded
    if not os.path.exists(absolute(output)):
        return ["the file is missing"]
    problems = [f"{p} changed" for kind in ("inputs", "code") for p, h in entry[kind].items() if not os.path.exists(absolute(p)) or sha(absolute(p)) != h]
    problems += [f"{n} is {v}, it was {entry['libraries'][n]}" for n, v in versions().items() if entry["libraries"].get(n) != v]
    return problems + (["the file itself changed after it was recorded"] if sha(absolute(output)) != entry["output"] else [])


def main():
    state = read()
    for output, entry in state.items():
        problems = stale(entry=entry, output=output)
        print(("STALE " if problems else "fresh ") + output + (": " + "; ".join(problems) if problems else f" (made {entry['time']})"))
    if not state:
        print("nothing recorded yet")


if __name__ == "__main__":
    main()
