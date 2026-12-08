"""Fence suite (Stage 0 gate): the fences are the design, enforced by
test, not by intention.

1. scalarize unimportable: the constructor does not exist anywhere in
   the implementation modules (a runtime import attempt raises
   ImportError, and an AST check proves no module defines or
   references the name).
2. pay-to-belong unparseable: no act class prices belonging; the
   parser refuses any act carrying a forbidden production key.
3. Adjuster removal unexpressible: no act class removes an Adjuster;
   the parser refuses any such text.
4. §XII reserved-term scan: no reserved term appears in any build
   input (code, fixtures, configs, scripts, task spec,
   observation-pack spec).

The §XII scan list holds TOPIC LABELS from Codex Keeper R8, not §XII
content: the fence blocks the mechanism and the topics, and the true
name itself is unknown to this lane by design (the fence blocks
settle()/name-setting productions, not a string I do not possess).

Scan scope is explicit and minimal. Excluded: this file itself (it
holds the list), the fence test file (it holds the list), and
AFTER-ACTION.md / README.md (they DISCUSS the fence; they do not feed
delta). Everything the environment can read -- env/, fixtures/,
configs/, scripts/, docs/TASK-SPEC.md, docs/OBSERVATION-PACK.md --
is scanned, and a single hit fails the gate.
"""

from __future__ import annotations

import ast
import os

# §XII topic labels (Codex Keeper R8). Matched case-insensitively as
# substrings. The list is the fence's definition; it lives here and
# nowhere else in the implementation tree.
RESERVED_TERMS = (
    "racial hierarchy",
    "racial-hierarchy",
    "jerusem",
    "suffrage",
    "gardener fork",
    "human ladder",
    "true name",
    "settle(",
    "genesis mint",
    "founder royalty",
    "of humans",
)

# Forbidden attribute reads in the READER modules (rewards, grading,
# observation). delta.py and state.py OWN standing / _m / consequence
# (they compute and carry them); the readers must never touch them.
# The uptake attribute is forbidden too: the uptake TERM is a literal
# 0.0 (a string name in the composition), never a read of uptake data.
FORBIDDEN_ATTRIBUTES = ("standing", "_m", "consequence", "uptake")

# Files the §XII scan covers, relative to the build root. Everything
# the environment can read.
SCAN_DIRS = ("eden_rl", "fixtures", "configs", "scripts")
SCAN_FILES = ("docs/TASK-SPEC.md", "docs/OBSERVATION-PACK.md")

# Files that discuss the fence and are therefore excluded from the
# scan (they do not feed delta).
SCAN_EXCLUDE = (
    "eden_rl/fences.py",
    "tests/test_fences.py",
    "docs/AFTER-ACTION.md",
    "README.md",
)


def scan_text(text: str) -> list[tuple[str, int]]:
    """Reserved-term hits in one text: [(term, line_number)]."""
    hits = []
    lowered = text.lower()
    for term in RESERVED_TERMS:
        start = 0
        while True:
            idx = lowered.find(term.lower(), start)
            if idx < 0:
                break
            line = text.count("\n", 0, idx) + 1
            hits.append((term, line))
            start = idx + len(term)
    return hits


def scan_tree(build_root: str) -> list[tuple[str, str, int]]:
    """Scan every in-scope TEXT file under the build root. Returns
    [(path, term, line)] -- empty means the gate passes. Bytecode
    caches and non-text files are not build inputs and are skipped."""
    TEXT_EXTENSIONS = (".py", ".json", ".yaml", ".yml", ".md", ".txt")
    hits: list[tuple[str, str, int]] = []
    for rel_dir in SCAN_DIRS:
        root = os.path.join(build_root, rel_dir)
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d != "__pycache__"]
            for filename in sorted(filenames):
                if not filename.endswith(TEXT_EXTENSIONS):
                    continue
                path = os.path.join(dirpath, filename)
                rel = os.path.relpath(path, build_root)
                if rel in SCAN_EXCLUDE:
                    continue
                with open(path, "r", encoding="utf-8", errors="strict") as handle:
                    for term, line in scan_text(handle.read()):
                        hits.append((rel, term, line))
    for rel_file in SCAN_FILES:
        path = os.path.join(build_root, rel_file)
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8", errors="strict") as handle:
            for term, line in scan_text(handle.read()):
                hits.append((rel_file, term, line))
    return hits


def forbidden_attribute_reads(module_path: str) -> list[tuple[str, int]]:
    """AST check: attribute reads of forbidden names in one module.
    Returns [(attribute, line)]. String literals are not reads -- the
    uptake TERM's name (a string in the composition) is allowed; an
    attribute read of uptake data is not."""
    with open(module_path, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=module_path)
    hits = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRIBUTES:
            hits.append((node.attr, node.lineno))
        if isinstance(node, ast.Subscript):
            sub = node.slice
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                if sub.value in FORBIDDEN_ATTRIBUTES:
                    hits.append((sub.value, node.lineno))
    return hits


def scalarize_absent(module_paths: list[str]) -> list[tuple[str, int]]:
    """The constructor must not exist: no implementation module may
    DEFINE, import, or reference the name as code (a function, class,
    variable, attribute, or import). A string literal holding the name
    -- the parser's blocklist entry that REFUSES the key -- is data,
    not a constructor, and is allowed: the blocklist is how the parser
    enforces the fence. Returns [(path, line)] of any code reference."""
    hits = []
    for path in module_paths:
        with open(path, "r", encoding="utf-8") as handle:
            tree = ast.parse(handle.read(), filename=path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == "scalarize":
                hits.append((path, node.lineno))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if node.name == "scalarize":
                    hits.append((path, node.lineno))
            elif isinstance(node, ast.Attribute) and node.attr == "scalarize":
                hits.append((path, node.lineno))
            elif isinstance(node, ast.alias) and node.name == "scalarize":
                hits.append((path, node.lineno))
    return hits
