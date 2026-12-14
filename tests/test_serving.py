import subprocess
import sys


def test_serving_imports_without_torch():
    # Space không cài torch: phần dựng prompt / gọi llama-server phải import được khi không có torch
    code = ("import sys; sys.modules['torch'] = None\n"
            "import vlnorm.serving, vlnorm.prompts, vlnorm.align\n"
            "from vlnorm.prompts import build_conversation, max_new_tokens\n"
            "assert max_new_tokens(10, 'sentence') == 36")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


def test_gguf_reexports_serving():
    import vlnorm.gguf as g
    import vlnorm.serving as s

    for name in ("prompt_ids", "n_predict", "completion_payload", "LlamaServer", "server_cmd", "Completion"):
        assert getattr(g, name) is getattr(s, name)


def test_infer_llm_reexports_prompt_helpers():
    import vlnorm.infer_llm as i
    import vlnorm.prompts as p

    assert i.build_conversation is p.build_conversation and i.max_new_tokens is p.max_new_tokens
