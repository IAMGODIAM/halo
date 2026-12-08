"""Render the pinned Ministral chat template (plain jinja2, CPU-only).

The pinned template (`ministral-chat.jinja`) is the repo's
`chat_template.jinja` verbatim. It uses three things plain jinja2
does not provide, all handled here and nowhere else:

* `strftime_now(...)` — the template stamps the current date into
  its default system prompt. Rendering is pinned to PINNED_DATE
  (2026-12-08) so a render is reproducible on any day. The opt
  recipe always passes an explicit system message, so the default
  system prompt is never actually injected — but the date is still
  computed at the top of the template, so the function must exist.
* `raise_exception(...)` — provided as a global that raises.
* `{% generation %}...{% endgeneration %}` — transformers-only
  markers that contribute no text. They are stripped before the
  template is compiled; the pinned file itself is never modified.

Cross-check: the generation-prompt render produced here tokenizes
to the same count (546 tokens on the HELLO probe) as
mistral-common 1.13.1 `encode_chat_completion` for the same
messages, so the render is faithful to the model's own encoder.

`bos_token` is `<s>` and `eos_token` is `</s>` (tokenizer_config.json).
"""
import re
from pathlib import Path

import jinja2

ROOT = Path(__file__).resolve().parent

PINNED_DATE = '2026-12-08'
PINNED_YESTERDAY = '2026-12-07'

MINIMAL_SYSTEM_PROMPT = (
    'You are an independent workflow adjudicator. Return only JSON.'
)

_GENERATION_RE = re.compile(r'\{%-?\s*generation\s*-?%\}')
_ENDGENERATION_RE = re.compile(r'\{%-?\s*endgeneration\s*-?%\}')


def _raise(message):
    raise ValueError(message)


def load_template():
    """Compile the pinned template once (parsing per row is ~100x slower)."""
    src = (ROOT / 'ministral-chat.jinja').read_text()
    src = _GENERATION_RE.sub('', src)
    src = _ENDGENERATION_RE.sub('', src)
    env = jinja2.Environment()
    env.globals['strftime_now'] = lambda fmt: PINNED_DATE
    env.globals['raise_exception'] = _raise
    return env.from_string(src)


_TEMPLATE = None


def get_template():
    global _TEMPLATE
    if _TEMPLATE is None:
        _TEMPLATE = load_template()
    return _TEMPLATE


def pinned_system_prompt():
    """The repo's SYSTEM_PROMPT.txt with the dates frozen to PINNED_DATE.

    Provenance (recorded in README.md and evidence/token-measurements.json):
    https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/resolve/main/SYSTEM_PROMPT.txt
    """
    text = (ROOT / 'ministral-system-prompt.txt').read_text()
    return text.replace('{today}', PINNED_DATE).replace('{yesterday}', PINNED_YESTERDAY)


def render(messages, add_generation_prompt=False):
    """Render messages through the pinned template. Deterministic."""
    return get_template().render(
        messages=messages, add_generation_prompt=add_generation_prompt,
        bos_token='<s>', eos_token='</s>')
