"""Reading and writing json files."""
import json


def read_json(path):
    with open(file=path) as f:
        return json.load(fp=f)


def read_text(path):
    with open(file=path) as f:
        return f.read()


def write_json(obj, path, **options):
    with open(file=path, mode="w") as f:
        json.dump(obj=obj, fp=f, **options)
