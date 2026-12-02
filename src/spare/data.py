"""Generate/freeze user-owned external inputs and adapt pinned upstream scorers."""

from functools import lru_cache
from pathlib import Path
import ast
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import List

from .config import file_sha256


RULER_PIN = "db43f92ff634bbce1c33d1fb15858aec4bba509a"
BASED_PIN = "7490f22bda3e38dc057bcbaffe6bdb09b4d475e6"
RULER_TASKS = {
    # task -> (upstream task family, paper seed base, generation cap)
    "niah_single_2": ("niah", 286000, 128),
    "niah_multikey_1": ("niah", 282500, 128),
    "niah_multivalue": ("niah", 282600, 128),
    "vt": ("variable_tracking", 286300, 30),
    "cwe": ("common_words_extraction", 286400, 120),
    "qa_1": ("qa", 286500, 32),
}
CONTEXTS = (4096, 16384, 32768, 65536)
BASED_TASKS = {
    "swde": "based_swde", "squad_completion": "based_squadv2", "fda": "based_fda",
    "triviaqa": "based_triviaqa", "nq": "based_nq", "drop": "based_drop",
}
BASED_CLASSES = {
    "swde": "SWDE", "squad_completion": "BasedSQUADCompletion", "fda": "FDA",
    "triviaqa": "BasedTriviaQA", "nq": "BasedNQ512", "drop": "BasedDrop",
}


def jsonl(path):
    with Path(path).open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def token_hash(tokens):
    return hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()


def verify_checkout(repo, revision, paths):
    """Execute only the pinned tracked scripts with clean contents."""
    repo = Path(repo).resolve()
    actual = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    modifications = subprocess.check_output(
        ["git", "-C", str(repo), "diff", "HEAD", "--name-only", "--", *paths], text=True)
    if actual != revision or modifications:
        raise ValueError(f"Expected unmodified source at {revision}")
    return repo


def _load_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if len(nodes) != len(names):
        raise ValueError("Pinned scorer structure differs from expectation")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@lru_cache
def scorer(kind, repo, task):
    """Return official aggregate scorer, using an explicitly trusted checkout."""
    if kind == "ruler":
        root = verify_checkout(repo, RULER_PIN, ["scripts"])
        source = root / "scripts/eval/synthetic/constants.py"
        post = root / "scripts/eval/evaluate.py"
        # Isolate the pinned upstream definitions from the upstream CLI and
        # NeMo import. Reuse its exact preprocessing and aggregate rounding.
        namespace = _load_functions(source, {"string_match_part", "string_match_all"}, {})
        clean = _load_functions(post, {"postprocess_pred"}, {"re": re})["postprocess_pred"]
        fn = namespace["string_match_part" if RULER_TASKS[task][0] == "qa" else "string_match_all"]

        def score(preds, refs):
            return fn([clean(p, {}) for p in preds], refs)
        return score, file_sha256(source)
    if kind == "contains":
        root = verify_checkout(repo, BASED_PIN, ["lm-eval-harness"])
        source = root / "lm-eval-harness/lm_eval/tasks" / BASED_TASKS[task] / "task.py"
        fn = _load_functions(source, {"contains_score"}, {"List": List, "re": re})["contains_score"]

        def score(preds, refs):
            return 100 * sum(bool(fn(p, r)) for p, r in zip(preds, refs, strict=True)) / len(preds)
        return score, file_sha256(source)
    raise ValueError("Unknown scorer")


def wikitext_windows(texts, tokenizer, count=256, width=512):
    """Use the first eligible distinct WikiText-103 raw training documents."""
    if count < 1:
        raise ValueError("Expected a positive number of calibration windows")
    parts, seen = [], set()
    rows = []
    for text in [*texts, "= sentinel ="]:
        heading = text.strip()
        if heading.startswith("= ") and heading.endswith(" =") and not heading.startswith("= ="):
            if parts:
                document = "".join(parts)
                digest = hashlib.sha256(document.encode()).hexdigest()
                tokens = tokenizer.encode(document, add_special_tokens=False)
                if len(tokens) >= width and digest not in seen:
                    seen.add(digest)
                    rows.append({"id": f"train-{len(rows)}", "input_ids": tokens[:width]})
                    if len(rows) == count:
                        return rows
            parts = [text]
        else:
            parts.append(text)
    raise ValueError(f"Expected {count} complete calibration windows; found {len(rows)}")


def freeze_associations(olmo, granite, backbone, samples_per_depth):
    from .association import record

    if not 1 <= samples_per_depth <= 256:
        raise ValueError("Choose one to 256 examples per retrieval depth")
    pool = []
    selected = olmo if backbone == "olmo" else granite
    for i in range(5000, olmo.vocab_size):
        word = olmo.decode([i], skip_special_tokens=False)
        if (re.fullmatch(r" [a-z]{5,7}", word)
                and all(len(t.encode(word, add_special_tokens=False)) == 1 for t in (olmo, granite))):
            pool.append((word[1:], selected.encode(word, add_special_tokens=False)[0]))
    if len(pool) < 500:
        raise ValueError("Pinned tokenizers did not produce the shared lexical pool")
    rows = []
    for n, start in ((64, 210000), (128, 211000)):
        for seed in range(start, start + samples_per_depth):
            row = record(selected, pool, n, seed)
            ids = selected.encode(row["prompt"])
            rows.append(dict(id=row["prompt_id"], input_ids=ids, n=n, seed=seed,
                             input_sha256=token_hash(ids), candidate_ids=row["candidate_ids"],
                             gold_index=row["gold_index"]))
    return rows


def _method(tree, cls, name):
    definition = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == cls)
    return next(node for node in definition.body if isinstance(node, ast.FunctionDef) and node.name == name)


def freeze_contains(repo, task, docs, tokenizer, dataset_revision, indices=None):
    """Use the pinned upstream crop and default prompt on a caller-owned cohort."""
    root = verify_checkout(repo, BASED_PIN, ["lm-eval-harness"])
    base = root / "lm-eval-harness/lm_eval"
    task_path = base / "tasks" / BASED_TASKS[task] / "task.py"
    task_tree = ast.parse(task_path.read_text())
    class_node = next(node for node in task_tree.body
                      if isinstance(node, ast.ClassDef) and node.name == BASED_CLASSES[task])
    methods = [node for node in class_node.body if isinstance(node, ast.FunctionDef)
               and node.name in {"doc_to_text", "cleaned_context"}]
    scope = {"re": re, "List": List}
    isolated = ast.ClassDef(name="UpstreamPrompt", bases=[], keywords=[], body=methods, decorator_list=[])
    crop_path = base / "api/task.py"
    crop = _method(ast.parse(crop_path.read_text()), "Task", "truncate_context")
    nodes = ast.fix_missing_locations(ast.Module(body=[isolated,crop], type_ignores=[]))
    exec(compile(nodes, str(task_path), "exec"), scope)

    class Config(dict):
        __getattr__ = dict.__getitem__

    class TokenizerCompat:
        def batch_encode_plus(self, strings, **kwargs):
            return tokenizer(strings, **kwargs)

        def decode(self, tokens, **kwargs):
            return tokenizer.decode(tokens, **kwargs)

    prompt = scope["UpstreamPrompt"]()
    proxy = SimpleNamespace(config=Config(task=BASED_TASKS[task], num_fewshot=0, repeats=1),
                            fewshot_context=lambda doc, _: prompt.doc_to_text(copy.deepcopy(doc)),
                            construct_requests=lambda **kwargs: kwargs)
    token_api = TokenizerCompat()
    singleton = task in ("swde", "fda", "squad_completion")
    context = "text" if task in ("swde", "fda") else "context"
    answer_field = "value" if singleton else "answers"
    chosen = list(range(len(docs))) if indices is None else indices
    if len(set(chosen)) != len(chosen) or any(type(i) is not int or not 0 <= i < len(docs) for i in chosen):
        raise ValueError("Invalid source cohort indices")
    rows, excluded = [], 0
    for index in chosen:
        doc = docs[index]
        requests, _ = scope["truncate_context"](
            proxy, copy.deepcopy(doc), index, tokenizer=token_api, context_length=2048,
            answer_length=50, sequence_length=2048, context_key=context, cutting_context=True,
            answer_key=[answer_field], id_start=index, skip_check_answer=False)
        if not requests:
            excluded += 1
            continue
        ids = tokenizer.encode(requests[0]["ctx"], add_special_tokens=False)[-2048:]
        identity = dict(task=task, dataset_revision=dataset_revision, source_row_index=index,
                        original_id=doc.get("doc_id", doc.get("id")))
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                          ensure_ascii=False).encode()).hexdigest()[:12]
        rows.append(dict(id=f"{task}_{index:05d}_{digest}", task=task, input_ids=ids,
                         input_sha256=token_hash(ids), generation_tokens=48,
                         answers=[doc[answer_field]] if singleton else list(doc[answer_field])))
    return rows, excluded


def freeze_ruler(repo, checkpoint, task, budget, samples=128, seed=None):
    from transformers import AutoTokenizer

    repo = verify_checkout(repo, RULER_PIN, ["scripts"])
    if task not in RULER_TASKS or budget not in CONTEXTS or samples < 1:
        raise ValueError("Use a configured RULER task and context budget with a positive sample count")
    _, base_seed, cap = RULER_TASKS[task]
    seed = base_seed + CONTEXTS.index(budget) if seed is None else seed
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    overhead = len(tokenizer.encode("", add_special_tokens=True))
    # The pinned orchestration script launches bare "python" subprocesses.
    # Keep its generators on the same tokenizer version as this caller.
    environment = dict(os.environ)
    environment["PATH"] = str(Path(sys.executable).parent) + os.pathsep + environment.get("PATH", "")
    with tempfile.TemporaryDirectory() as temp:
        subprocess.run([sys.executable, str(repo / "scripts/data/prepare.py"),
                        "--save_dir", temp, "--task", task, "--tokenizer_path", str(Path(checkpoint).resolve()),
                        "--tokenizer_type", "hf", "--max_seq_length", str(budget-overhead),
                        "--model_template_type", "base", "--num_samples", str(samples),
                        "--random_seed", str(seed)], cwd=repo, env=environment, check=True)
        raw = Path(temp) / task / "validation.jsonl"
        if not raw.is_file():
            raise RuntimeError("Pinned RULER generator did not produce validation.jsonl; inspect its output")
        generated = jsonl(raw)
        source_sha = file_sha256(raw)

    rows = []
    for row in generated:
        prompt = row["input"] + row.get("answer_prefix", "")
        tokens = tokenizer.encode(prompt, add_special_tokens=True)
        if len(tokens) + cap > budget:
            raise ValueError("Official input plus the generation cap exceeds the context budget")
        rows.append(dict(id=f"{task}:{budget}:{row['index']}", task=task, input_ids=tokens,
                         input_sha256=token_hash(tokens), answers=row["outputs"], generation_tokens=cap))
    if len(rows) != samples or len({r["id"] for r in rows}) != samples or len({r["input_sha256"] for r in rows}) != samples:
        raise ValueError("Incorrect number of unique generated examples")
    return rows, dict(task=task, budget=budget, seed=seed, samples=samples,
                      generation_tokens=cap, ruler_revision=RULER_PIN, raw_sha256=source_sha)
