"""The exact prompt text of one item, as the LLM receives it and as the page shows it."""
from decimal import ROUND_HALF_UP, Decimal


HEADER        = "{who} example {i} (activation strength=XX.XX, dataset=Dataset_name_{i}, skew in the dataset=XX.XX):\n```\n[EXAMPLE {i}]\n```"
HEADER_STRATA = "{who} example {i} (activation strength=+X.XX, dataset=Dataset_name_{i}/Stratum_name_{i}, skew=XX.X%, stratum share=XX.X%):\n```\n[EXAMPLE {i}]\n```"


HEADER_STRATUM = "{who} example {i} (activation strength=+X.XX, stratum=Stratum_name_{i}, skew=XX.X%, stratum share=XX.X%):\n```\n[EXAMPLE {i}]\n```"


def fill(text, old, new):
    # index raises when the placeholder is missing
    i = text.index(old)
    return text[:i] + new + text[i + len(old):]


def half_up(value, places=2):
    # halves up, so Python and the page print the same number, and no negative zero
    return float(Decimal(str(value)).quantize(Decimal(1).scaleb(-places), ROUND_HALF_UP)) + 0.0


def expand_examples(template, item, header):
    # the template shows two examples and "...", every example of the item gets its own block
    head   = template[:template.index("Human example 1 (")]
    blocks = [header.format(who=who, i=i) for who, key in (("Human", "human"), ("AI", "ai")) for i in range(1, len(item[key]) + 1)]
    return head + "\n\n".join(blocks)


def fill_processes(template, item):
    processes = "[" + ",\n".join("{" + f"{p['name']} : {p['process']}" + "}" for p in item["processes"]) + "]"
    return fill(text=template, old="[{[NAME] : [PROCESS]}]", new=processes)


def fill_examples(text, item, header, line):
    for who, key in (("Human", "human"), ("AI", "ai")):
        for i, example in enumerate(item[key], 1):
            text = fill(text=text, old=header.format(who=who, i=i), new=f"{who} example {i} ({line(example)}):\n```\n{example['text']}\n```")
    return text


def render_description(template, item):
    out = fill(text=template, old="[DESCRIPTION]", new=item["description"])
    for who, key in (("Human", "human"), ("AI", "ai")):
        for i, example in enumerate(item[key], 1):
            out = fill(text=out, old=f"{who} example {i}:\n```\n[EXAMPLE {i}]", new=f"{who} example {i}:\n```\n{example}")
    return out


def render_datasets(template, item):
    line = lambda ex: f"activation strength={ex['act']:.2f}, dataset={ex['dataset']}, skew in the dataset={ex['skew']:.2f}"
    return fill_examples(text=fill_processes(template=template, item=item), item=item, header=HEADER, line=line)


def render_strata(template, item):
    line = lambda ex: (f"activation strength={ex['act_z']:+.2f}, dataset={ex['dataset']}/{ex['domain']}, "
                       f"skew={ex['stratum_skew']:.1f}%, stratum share={ex['stratum_share']:.1f}%")
    text = fill_processes(template=expand_examples(template=template, item=item, header=HEADER_STRATA), item=item)
    return fill_examples(text=text, item=item, header=HEADER_STRATA, line=line)


def render_stratum(template, item):
    line = lambda ex: f"activation strength={ex['act_z']:+.2f}, stratum={ex['stratum']}, skew={ex['stratum_skew']:.1f}%, stratum share={ex['stratum_share']:.1f}%"
    return fill_examples(text=expand_examples(template=template, item=item, header=HEADER_STRATUM), item=item, header=HEADER_STRATUM, line=line)


RENDERERS = {"round1": render_description, "round2": render_datasets, "round3": render_strata, "round4": render_stratum, "round5": render_stratum}
