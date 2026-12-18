import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "train"))
from sft_data import build_example

def render(msgs, tools, gen):          # a tiny stand-in for a ChatML template
    s = ""
    for m in msgs:
        body = m["content"] + "".join("<call>" + json.dumps(tc["function"]["arguments"]) + "</call>" for tc in m.get("tool_calls", []))
        s += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
    return s + ("<|im_start|>assistant\n" if gen else "")

def tokenize(text):                    # one token per character
    return [ord(c) for c in text], [(i, i + 1) for i in range(len(text))]

def test_only_assistant_turns_are_trained():
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "USER"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "x", "arguments": "{\"a\": 1}"}}]},
            {"role": "tool", "content": "RESULT"}, {"role": "assistant", "content": "FINAL"}]
    ex = build_example(msgs, [], render, tokenize)
    trained = "".join(chr(t) for t, l in zip(ex["input_ids"], ex["labels"]) if l != -100)
    assert "FINAL" in trained and "<call>" in trained and trained.count("<|im_end|>") == 2
    assert "USER" not in trained and "RESULT" not in trained and "SYS" not in trained
