"""Build an English-language learning corpus from WordNet and Universal Dependencies EWT."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from nltk.corpus import wordnet as wn

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "english"
OUT = ROOT / "artifacts" / "english-foundation-corpus.txt"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def clean(value: str) -> str:
    return " ".join(value.replace("_", " ").split())


def build_wordnet() -> list[str]:
    records: list[str] = []
    for synset in wn.all_synsets():
        lemmas = [clean(item.name()) for item in synset.lemmas()]
        if not lemmas:
            continue
        head = lemmas[0]
        records.append(
            f"Word: {head}. Part of speech: {synset.pos()}. "
            f"Meaning: {synset.definition()}."
        )
        if len(lemmas) > 1:
            records.append(f"Words with a closely related sense: {', '.join(lemmas)}.")
        examples = synset.examples()
        for example in examples[:3]:
            records.append(f"Example of {head} in context: {example}")
        antonyms = sorted({clean(a.name()) for lemma in synset.lemmas() for a in lemma.antonyms()})
        if antonyms:
            records.append(f"Antonyms associated with this sense of {head}: {', '.join(antonyms)}.")
        for label, related in (
            ("more general concepts", synset.hypernyms()),
            ("more specific concepts", synset.hyponyms()),
            ("part-whole parent concepts", synset.part_holonyms()),
            ("component concepts", synset.part_meronyms()),
        ):
            names = sorted({clean(item.lemmas()[0].name()) for item in related if item.lemmas()})
            if names:
                records.append(f"Semantic relations for {head}: {label}: {', '.join(names[:12])}.")
    return records


def build_ud() -> list[str]:
    records: list[str] = []
    files = sorted(DATA.glob("*.conllu"))
    if not files:
        raise SystemExit("No Universal Dependencies .conllu files found")
    for path in files:
        sentence: list[dict[str, str]] = []
        for raw in path.read_text(encoding="utf-8").splitlines() + [""]:
            if not raw.strip():
                if sentence:
                    words = [item["form"] for item in sentence]
                    rendered = " ".join(words).replace(" ,", ",").replace(" .", ".")
                    records.append(f"English sentence example: {rendered}")
                    for item in sentence:
                        if item["head"] == "0":
                            head = "ROOT"
                        else:
                            parent = next((x["form"] for x in sentence if x["id"] == item["head"]), "unknown")
                            head = parent
                        feats = item["feats"] if item["feats"] != "_" else "no listed morphological features"
                        records.append(
                            f"In the sentence '{rendered}', the word '{item['form']}' has lemma "
                            f"'{item['lemma']}', universal part of speech {item['upos']}, "
                            f"grammatical relation {item['deprel']} to '{head}', and features {feats}."
                        )
                    sentence = []
                continue
            if raw.startswith("#"):
                continue
            fields = raw.split("\t")
            if len(fields) != 10 or "-" in fields[0] or "." in fields[0]:
                continue
            if fields[1] == "_" or fields[3] == "_":
                continue
            sentence.append({
                "id": fields[0], "form": fields[1], "lemma": fields[2],
                "upos": fields[3], "feats": fields[5], "head": fields[6],
                "deprel": fields[7],
            })
    return records


def main() -> None:
    records = [
        "English language learning corpus. Learn words, meanings, senses, grammar, "
        "semantic relations, morphology, syntax, and contextual usage from examples.",
        *build_wordnet(),
        *build_ud(),
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(records) + "\n", encoding="utf-8")
    sources = []
    for path in sorted(DATA.rglob("*")):
        if path.is_file():
            sources.append({
                "path": str(path.relative_to(ROOT)),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            })
    manifest = {
        "format": "rid-gpt-english-foundation-corpus-v1",
        "corpus": str(OUT.relative_to(ROOT)),
        "corpus_bytes": OUT.stat().st_size,
        "corpus_sha256": sha256(OUT),
        "record_count": len(records),
        "sources": sources,
        "source_notes": [
            "WordNet 3.0: Princeton University, WordNet license and attribution required.",
            "Universal Dependencies English EWT: CC BY-SA 4.0; preserve attribution and share-alike obligations.",
            "The training corpus is a derived compilation; review source terms before redistribution.",
        ],
    }
    (OUT.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"records={len(records)} bytes={OUT.stat().st_size} sha256={manifest['corpus_sha256']}")


if __name__ == "__main__":
    main()
