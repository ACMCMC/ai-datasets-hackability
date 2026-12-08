"""Writes one round: items.json, key.json and the standalone annotation page."""
import hashlib
import json
import os

from annotations.files import read_text, write_json
from annotations.settings import HERE


def with_hash(data):
    data["hash"] = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:10]
    return data["hash"]


def write_round(name, data, key, page=True):
    with_hash(data=data)
    folder = f"{HERE}/{name}"
    os.makedirs(name=folder, exist_ok=True)

    write_json(obj=data, path=f"{folder}/items.json", ensure_ascii=False, indent=1)
    write_json(obj=key, path=f"{folder}/key.json", indent=1)

    if not page:
        return data["hash"]

    # the page embeds the data, "</" is escaped so it cannot close the script tag
    page = read_text(path=f"{HERE}/annotate.html").replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
    with open(f"{folder}/annotate_{name}.html", "w") as f:
        f.write(page)

    return data["hash"]
