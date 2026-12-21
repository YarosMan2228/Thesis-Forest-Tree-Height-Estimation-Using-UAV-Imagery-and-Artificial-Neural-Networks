"""The help knowledge base and the interface dictionary: complete in EN/LV/RU, consistent with the server's codes."""
import json
import os
import re
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path

import pytest

SITE = Path(__file__).resolve().parents[1]
LANGS = ("en", "lv", "ru")
GROUPS = {"upload", "results", "troubleshooting", "about"}
FAQ = json.loads((SITE / "helpdata" / "faq.json").read_text(encoding="utf-8"))
ITEMS = FAQ["items"]
IDS = [it["id"] for it in ITEMS]
PUNCT = set(".,!?;:()«»\"“”„'’/\\–—-")  # stripped from the question by norm() in js/common.js
SAFE_TAGS = {"b", "i", "em", "strong", "code", "a", "br", "ul", "ol", "li", "p", "span"}


def server_codes(pattern: str) -> set[str]:
    return {m for p in (SITE / "server").glob("*.py") for m in re.findall(pattern, p.read_text(encoding="utf-8"))}


def i18n_blocks() -> dict[str, str]:
    """The source of each language object of js/i18n.js with string literals removed, so only keys remain."""
    src = (SITE / "js" / "i18n.js").read_text(encoding="utf-8")
    src = re.sub(r'"(?:[^"\\]|\\.)*"|`(?:[^`\\]|\\.)*`', '""', src)
    starts = {l: src.index(f"\n  {l}: {{") for l in LANGS}
    order = sorted(LANGS, key=starts.get)
    return {l: src[starts[l]:(starts[order[i + 1]] if i + 1 < len(order) else len(src))] for i, l in enumerate(order)}


def keys(block: str) -> set[str]:
    return set(re.findall(r"([A-Za-z_]\w*)\s*:", block)) - set(LANGS)


class _Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags, self.attrs = set(), set()

    def handle_starttag(self, tag, attrs):
        self.tags.add(tag)
        self.attrs |= {(tag, k) for k, _ in attrs}


def test_faq_ids_unique_and_groups_known():
    assert FAQ["version"] == 1
    assert len(IDS) == len(set(IDS)) >= 15
    assert all(re.fullmatch(r"[a-z][a-z0-9_]*", i) for i in IDS)
    assert {it["group"] for it in ITEMS} == GROUPS


@pytest.mark.parametrize("item", ITEMS, ids=IDS)
def test_faq_item_complete_in_three_languages(item):
    for field in ("q", "a", "keywords"):
        assert set(item[field]) == set(LANGS), (item["id"], field)
    for l in LANGS:
        assert item["q"][l].strip() and item["a"][l].strip()
        assert item["keywords"][l] and all(isinstance(k, str) and k.strip() for k in item["keywords"][l])
        bad = [k for k in item["keywords"][l] if PUNCT & set(k) or k != k.lower()]
        assert not bad, f"{item['id']}/{l}: keywords that norm() can never match: {bad}"


@pytest.mark.parametrize("item", ITEMS, ids=IDS)
def test_faq_answers_use_safe_markup(item):
    """Answers go into innerHTML: only simple formatting and plain links, no scripts, handlers or styles."""
    for l in LANGS:
        p = _Tags()
        p.feed(item["a"][l])
        assert p.tags <= SAFE_TAGS, (item["id"], l, p.tags - SAFE_TAGS)
        assert {a for _, a in p.attrs} <= {"href", "class"}, (item["id"], l, p.attrs)
        assert "javascript:" not in item["a"][l].lower()


def test_faq_ids_referenced_by_pages_exist():
    refs = set()
    for p in [*SITE.glob("*.html"), *(SITE / "js").glob("*.js"), SITE / "helpdata" / "faq.json"]:
        t = p.read_text(encoding="utf-8")
        refs |= set(re.findall(r"/help#([a-z_]+)", t))
        for lst in re.findall(r"T\.chat\(\[([^\]]*)\]\)", t):
            refs |= set(re.findall(r'"([a-z_]+)"', lst))
    assert refs and refs <= set(IDS), refs - set(IDS)


def test_dictionary_has_the_same_keys_in_three_languages():
    b = i18n_blocks()
    en = keys(b["en"])
    assert len(en) > 80
    for l in ("lv", "ru"):
        assert keys(b[l]) == en, (l, sorted(en ^ keys(b[l])))


def test_every_server_error_and_warning_is_translated():
    """Every code the server can send reaches the page in the reader's language: AppError codes, JSON error literals, the
    form-field codes, the check_range codes and the warnings (journal 449)."""
    errors = (server_codes(r'AppError\(\s*"([a-z_]+)"') | server_codes(r'"error":\s*"([a-z_]+)"')
              | server_codes(r'"([a-z]+_invalid|file_missing)"'))
    errors -= {"not_found"}  # only for missing job files, never shown: the page maps a 404 to "expired"
    warnings = server_codes(r'warnings\.append\(\s*"([a-z_]+)"\)') | server_codes(r'\["(no_camera)"\]')
    assert {"pixel_size_missing", "no_overlap", "file_too_large", "forbidden", "gsd_invalid", "altitude_invalid",
            "focal_invalid", "score_invalid", "file_missing", "model_changed", "cancelled", "busy"} <= errors
    assert {"edge_crowns", "crowns_no_window", "no_camera", "pairs_skipped", "trees_without_height"} <= warnings
    for l, block in i18n_blocks().items():
        err = block[block.index("err: {"):]
        warn = block[block.index("warn: {"):block.index("err: {")]
        assert errors <= keys(err[:err.index("}")]), (l, errors - keys(err[:err.index("}")]))
        assert warnings <= keys(warn), (l, warnings - keys(warn))


def test_every_pair_status_is_translated():
    """The status column of the pairs table shows words, not the pipeline's English reasons (audit SITE-10)."""
    src = (SITE / "server" / "inference.py").read_text(encoding="utf-8")
    codes = set(re.findall(r'"status":\s*"([a-z_]+)"', src)) | set(re.findall(r'return "([a-z_]+)"', src))
    codes -= {"ok"}
    assert {"rotation", "tilt", "no_motion", "few_matches", "not_aligned", "no_crowns_a"} <= codes
    for l, block in i18n_blocks().items():
        ps = block[block.index("pair_status: {"):]
        assert codes <= keys(ps[:ps.index("}")]), (l, codes - keys(ps[:ps.index("}")]))


def test_pages_use_known_dictionary_keys():
    en = keys(i18n_blocks()["en"])
    for page in ("app.html", "help.html"):
        used = set(re.findall(r'data-i18n(?:-ph|-aria)?="([a-z_0-9]+)"', (SITE / page).read_text(encoding="utf-8")))
        assert used and used <= en, (page, used - en)


NODE_CHECK = r"""
const fs = require("fs"), path = require("path"), site = process.env.TVT_SITE;
global.window = {}; global.navigator = { language: "en" }; global.location = { hash: "" };
global.localStorage = { getItem: () => null, setItem: () => {} };
global.document = { querySelectorAll: () => [], documentElement: {} };
const faq = JSON.parse(fs.readFileSync(path.join(site, "helpdata", "faq.json"), "utf8"));
global.fetch = async () => ({ json: async () => faq });
eval(fs.readFileSync(path.join(site, "js", "i18n.js"), "utf8"));
eval(fs.readFileSync(path.join(site, "js", "common.js"), "utf8"));
(async () => {
  await window.TVT.loadFaq();
  const qs = JSON.parse(fs.readFileSync(0, "utf8"));
  const out = {};
  for (const q of qs) { const it = window.TVT.match(q); out[q] = it ? it.id : null; }
  process.stdout.write(JSON.stringify(out));
})();
"""

CHAT_CASES = {
    "What can I upload?": "what_upload",
    "how accurate are the heights": "accuracy",
    "Kāda ir precizitāte?": "accuracy",
    "Какая точность?": "accuracy",
    "my jpg has no pixel size": "pixel_size",
    "Что значит ошибка выравнивания?": "align_error",
    "Снимки не совмещаются": "align_error",
    "What is the error of the model?": "accuracy",
    "Какая ошибка у модели?": "accuracy",
    "На какой высоте летать?": "pair_requirements",
    "Kādā augstumā lidot?": "pair_requirements",
    "Why is my result gone?": "expired_link",
    "Почему пропал результат?": "expired_link",
    "Kāpēc pazuda rezultāts?": "expired_link",
    "kā lejupielādēt rezultātus": "export",
    "Где скачать CSV?": "export",
    "are my photos sent anywhere": "privacy",
    "why is it so slow": "slow",
    "some trees are missing": "missing_crowns",
    "what is parallax": "what_parallax",
    "asdf qwerty": None,
}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is not installed")
def test_chat_routes_typical_questions():
    """The real matcher of js/common.js, run in Node, sends typical questions in the three languages to the right answer."""
    r = subprocess.run(["node", "-e", NODE_CHECK], input=json.dumps(list(CHAT_CASES)), capture_output=True,
                       env={**os.environ, "TVT_SITE": str(SITE)},
                       text=True, encoding="utf-8", timeout=60)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    wrong = {q: (got[q], want) for q, want in CHAT_CASES.items() if got[q] != want}
    assert not wrong, wrong
