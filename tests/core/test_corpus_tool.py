"""
Tests for corpus/main.py, the seed-migration tool.

It used to be split over several modules, two of which were never
committed: `translate-llm --auto` then failed with ModuleNotFoundError on
any fresh checkout. Everything is one file now; these tests import it the
way a user runs it and exercise the offline parts on a small database.
No test here talks to an LLM.
"""

import argparse
import importlib.util
import json
import os
import sqlite3
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)


def _load():
    spec = importlib.util.spec_from_file_location(
        "ffl_corpus_main_test", os.path.join(ROOT, "corpus", "main.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cm = _load()


def _ns(**kw):
    return argparse.Namespace(**kw)


# ---------------------------------------------------------------------------
# the language table
# ---------------------------------------------------------------------------

def test_every_project_has_a_language_family():
    """An adapter missing from the table falls through to its own name,
    inventing a language nobody translates into."""
    tracked = {d for d in os.listdir(os.path.join(ROOT, "projects"))
               if os.path.isfile(os.path.join(ROOT, "projects", d, "driver.py"))}
    assert tracked - set(cm.PROJECT_FAMILY) == set()
    assert set(cm.PROJECT_FAMILY) - tracked == set(), "table names a project that does not exist"


@pytest.mark.parametrize("name,family,lang", [
    ("clang", "c/cpp", "c"), ("v8", "javascript", "javascript"),
    ("xla", "hlo", "hlo"), ("hlo", "hlo", "hlo"), ("wamr", "wat", "wat"),
    ("tvm", "tvmscript", "tvmscript"), ("cpp", "c/cpp", "c"),
])
def test_project_family_and_lang(name, family, lang):
    assert cm.project_to_family(name) == family
    assert cm.project_to_lang(name) == lang


def test_family_to_project_returns_a_real_directory():
    for fam in cm.FAMILIES:
        assert os.path.isdir(os.path.join(ROOT, "projects", cm.family_to_project(fam))), fam


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

def test_defaults_carry_no_credentials():
    assert cm.DEFAULT_CONFIG["llm"]["api_key"] == ""
    src = open(os.path.join(ROOT, "corpus", "main.py"), encoding="utf-8").read()
    for prefix in ("sk-proj-", "sk-ant-"):
        assert prefix not in src


def test_config_file_overrides_defaults_key_by_key(tmp_path, monkeypatch):
    cfg = tmp_path / "config.yaml"
    cfg.write_text("llm:\n  model: m2\n  api_key: ''\ntranslation:\n  limit: 7\n")
    monkeypatch.setattr(cm, "CORPUS_CONFIG", cfg)
    got = cm.load_corpus_config()
    assert got["llm"]["model"] == "m2"
    assert got["llm"]["provider"] == cm.DEFAULT_CONFIG["llm"]["provider"]  # kept
    assert got["llm"]["api_key"] == ""                                    # empty keeps default
    assert got["translation"]["limit"] == 7
    assert got["translation"]["concurrency"] == cm.DEFAULT_CONFIG["translation"]["concurrency"]


def test_api_key_falls_back_to_the_environment(monkeypatch):
    monkeypatch.setenv("LLM_API_KEY", "from-env")
    gen = cm.LLMGenerator({"llm": {"provider": "vllm", "api_key": ""}})
    assert gen.api_key == "from-env"


# ---------------------------------------------------------------------------
# pure helpers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("src,lang", [
    ("<?php echo 1;", "phpt"),
    ("(module (func $f (result i32) i32.const 1))", "wat"),
    ("#include <stdio.h>\nint main(void) { return 0; }", "c"),
    ("fn main() { let mut x = 1; }", "rust"),
    ("def f(x):\n    return x\n", "python"),
    ("HloModule m\nENTRY %e { ROOT %c = f32[] constant(1) }", "hlo"),
])
def test_sniff(src, lang):
    assert cm.sniff(src) == lang


def test_resolve_prefers_type_then_extension_then_sniff():
    assert cm.resolve("a.txt", "<?php", json.dumps({"type": "go"})) == ("go", "type")
    assert cm.resolve("a.rs", "<?php", None) == ("rust", "extension")
    assert cm.resolve("a.txt", "<?php echo 1;", None) == ("phpt", "sniff")


def test_alpha_normalise_keeps_callees():
    """`b = asinh(a)` and `b = ceiling(a)` exercise different intrinsics
    and must not collapse into one type-2 clone."""
    a = cm.alpha_normalise(cm.tokenise("b = asinh(a)"), set())
    b = cm.alpha_normalise(cm.tokenise("b = ceiling(a)"), set())
    c = cm.alpha_normalise(cm.tokenise("y = asinh(x)"), set())
    assert a != b and a == c


def test_allocate_batch_water_fills():
    plan = cm.allocate_batch({"a": 0, "b": 10, "c": 100}, 30)
    assert sum(plan.values()) == 30
    assert plan == {"a": 20, "b": 10}


def test_translate_prompt_mentions_both_languages_and_the_error():
    p = cm.translate_prompt("int x;", "C", "Go", previous_error="boom")
    assert "from C to Go" in p and "boom" in p and p.endswith("Please fix the code to resolve this error.")


def test_clean_response_strips_a_code_fence():
    assert cm._batch_clean("```go\npackage main\n```") == "package main"


def test_token_budget_stops_at_the_limit():
    b = cm.TokenBudget(100)
    b.charge({"total": 60})
    assert not b.exhausted()
    b.charge({"total": 60})
    assert b.exhausted()


# ---------------------------------------------------------------------------
# commands on a small database
# ---------------------------------------------------------------------------

SEEDS = [
    ("php", "a.phpt", "<?php\n$x = 1;\n$y = $x + 2;\nvar_dump($y);\n// " + "pad " * 30, {"type": "phpt"}),
    ("php", "b.phpt", "<?php\n$p = 1;\n$q = $p + 2;\nvar_dump($q);\n// " + "pad " * 31, {"type": "phpt"}),
    ("rust", "c.rs", "fn main() {\n    let mut v = vec![1, 2, 3];\n    for i in 0..3 { v[i] += 1; }\n"
                     "    println!(\"{:?}\", v);\n}\n", {}),
    ("clang", "shell.c", "// RUN: %clang %s\n// CHECK: x\n", {"type": "c"}),
]


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "corpus.db"
    conn = sqlite3.connect(path)
    conn.execute("""CREATE TABLE corpus (
        id INTEGER PRIMARY KEY AUTOINCREMENT, project TEXT NOT NULL,
        name TEXT NOT NULL, program TEXT NOT NULL,
        translations TEXT NOT NULL DEFAULT '{}', metadata TEXT,
        UNIQUE(project, name))""")
    conn.executemany("INSERT INTO corpus (project, name, program, metadata) VALUES (?,?,?,?)",
                     [(p, n, prog, json.dumps(m)) for p, n, prog, m in SEEDS])
    conn.commit()
    conn.close()
    return path


def test_add_language_labels_every_seed(db):
    cm.cmd_add_language(_ns(db=db, dry_run=False))
    rows = dict(sqlite3.connect(db).execute("select name, family from corpus"))
    assert rows == {"a.phpt": "phpt", "b.phpt": "phpt", "c.rs": "rust", "shell.c": "c/cpp"}


def test_prune_drops_shells_and_clones_and_records_them(db):
    cm.cmd_prune(_ns(db=db, dry_run=False, min_tokens=cm.MIN_TOKENS))
    conn = sqlite3.connect(db)
    left = {n for (n,) in conn.execute("select name from corpus")}
    pruned = dict(conn.execute("select name, reason from pruned"))
    assert "shell.c" not in left and pruned["shell.c"] == "shell"
    # a.phpt and b.phpt are the same program up to renaming; the shorter stays
    assert left == {"a.phpt", "c.rs"} and pruned["b.phpt"] == "type-2"


def test_prune_never_drops_a_translated_seed(db):
    conn = sqlite3.connect(db)
    conn.execute("update corpus set translations = ? where name = 'b.phpt'",
                 (json.dumps({"go": "package main"}),))
    conn.commit()
    cm.cmd_prune(_ns(db=db, dry_run=False, min_tokens=cm.MIN_TOKENS))
    left = {n for (n,) in sqlite3.connect(db).execute("select name from corpus")}
    assert "b.phpt" in left and "a.phpt" not in left


def test_prune_never_drops_a_curated_seed(db):
    conn = sqlite3.connect(db)
    conn.execute("update corpus set metadata = ? where name = 'b.phpt'",
                 (json.dumps({"type": "phpt", "seed_for": {"php": {"new_blocks": 12}}}),))
    conn.commit()
    cm.cmd_prune(_ns(db=db, dry_run=False, min_tokens=cm.MIN_TOKENS))
    left = {n for (n,) in sqlite3.connect(db).execute("select name from corpus")}
    assert "b.phpt" in left and "a.phpt" not in left


def test_trim_translations_drops_only_oversized_ones(db):
    conn = sqlite3.connect(db)
    conn.execute("update corpus set translations = ? where name = 'c.rs'",
                 (json.dumps({"go": "package main", "mlir": "x" * 9000}),))
    conn.commit()
    cm.cmd_trim_translations(_ns(db=db, dry_run=False, max_bytes=8192))
    rows = {n: json.loads(t) for n, t in
            sqlite3.connect(db).execute("select name, translations from corpus")}
    assert rows["c.rs"] == {"go": "package main"} and len(rows) == len(SEEDS)


def test_oversized_llm_output_is_not_a_translation(monkeypatch):
    gen = cm.LLMGenerator.__new__(cm.LLMGenerator)
    monkeypatch.setattr(cm.LLMGenerator, "_call_api",
                        lambda self, prompt: "y" * (cm.MAX_TRANSLATION_BYTES + 1))
    assert gen.translate("int main(){}", "C", "Go") is None


def test_rebuild_refuses_to_discard_an_existing_corpus(db):
    with pytest.raises(SystemExit):
        cm.cmd_rebuild(_ns(db=str(db), overwrite=False, max_bytes=None))
    assert db.exists()


def test_translate_dry_run_selects_without_calling_a_model(db, capsys, monkeypatch):
    cm.cmd_add_language(_ns(db=db, dry_run=False))
    monkeypatch.setattr(cm, "CORPUS_CONFIG", db.parent / "absent.yaml")
    monkeypatch.setattr(cm.LLMGenerator, "_call_api",
                        lambda self, prompt: pytest.fail("dry run called the model"))
    conn = cm.get_db(str(db))
    args = _ns(target="go", project=None, source=None, concurrency=None, auto=False,
               claude_batch=False, exclude=None, rounds=None, seed=None, token_budget=None,
               limit=None, force=False, refine=False, filter=None, avoid=None, extra="",
               dry_run=True, verbose=False, db=str(db))
    cm.cmd_translate_llm(args, conn)
    out = capsys.readouterr().out
    assert "Translating 4 entries" in out and "nothing translated" in out


def test_set_translation_round_trips(db):
    conn = cm.get_db(str(db))
    cm.set_translation(conn, 1, "go", "package main")
    assert json.loads(conn.execute("select translations from corpus where id = 1").fetchone()[0]) \
        == {"go": "package main"}
