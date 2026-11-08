import re

STOP = set("""a an the of and or to in on for with by is are was were be been it its this that these those as at from
which who whom what when where how do does did can could should would may might will not no i you he she they we our
your their his her my me us them than then so if but about into over after before also has have had there here
any all each both more most some such only own same too very just up out off s t""".split())

_tok = re.compile(r"[a-z0-9]+(?:[-'+][a-z0-9]+)*")


def tokenize(text, stop=True):
    """Lowercase word tokens; hyphenated tokens (e.g. e-4471) are emitted whole and as parts."""
    out = []
    for t in _tok.findall(text.lower()):
        parts = re.split(r"[-'+]", t)
        cands = [t] + (parts if len(parts) > 1 else [])
        for c in cands:
            if c and not (stop and c in STOP):
                out.append(c)
    return out


_sent = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])|\n{2,}|\n(?=[#\-*])")


def sentences(text):
    return [s.strip() for s in _sent.split(text) if s and s.strip()]


def norm(s):
    return re.sub(r"\s+", " ", s.lower()).strip()
