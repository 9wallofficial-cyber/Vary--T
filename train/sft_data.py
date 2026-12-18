"""Turn a conversation into (input_ids, labels) where ONLY the assistant's own turns are trained on.
Kept separate from the training script so it can be unit-tested without a GPU."""
import json

END = "<|im_end|>"

def fix_msgs(msgs):
    """chat templates want tool-call arguments as a dict, the files store them as a JSON string"""
    out = []
    for m in msgs:
        m = dict(m)
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                f = dict(tc["function"])
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"] or "{}")
                tcs.append({"type": "function", "function": f, "id": tc.get("id")})
            m["tool_calls"] = tcs
        if m.get("content") is None:
            m["content"] = ""
        out.append(m)
    return out

def build_example(msgs, tools, render, tokenize, max_len=4096):
    """render(msgs, tools, add_generation_prompt) -> text ;  tokenize(text) -> (ids, [(start,end) char offsets])
    returns dict(input_ids, labels) or None when the template does not nest (we then skip the example instead of training on garbage)."""
    msgs = fix_msgs(msgs)
    full = render(msgs, tools, False)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prefix = render(msgs[:i], tools, True)
        if not full.startswith(prefix):
            return None
        end = full.find(END, len(prefix))
        if end < 0:
            return None
        spans.append((len(prefix), end + len(END)))
    if not spans:
        return None
    ids, offs = tokenize(full)
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    for k, (a, b) in enumerate(offs):
        if any(s <= a and b <= e for s, e in spans) and b > a:
            labels[k] = ids[k]
    return {"input_ids": ids, "labels": labels}
