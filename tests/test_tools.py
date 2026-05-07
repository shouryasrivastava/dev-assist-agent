"""
Unit tests for agent tools.
Run with: pytest tests/ -v
"""

import pytest
from agent.tools import run_python_snippet, format_structured_output


class TestRunPythonSnippet:
    def test_basic_arithmetic(self):
        result = run_python_snippet.invoke("print(2 + 2)")
        assert result == "4"

    def test_string_operation(self):
        result = run_python_snippet.invoke("print('hello'.upper())")
        assert result == "HELLO"

    def test_multiline_code(self):
        code = "x = [i**2 for i in range(5)]\nprint(x)"
        result = run_python_snippet.invoke(code)
        assert result == "[0, 1, 4, 9, 16]"

    def test_syntax_error_handled(self):
        result = run_python_snippet.invoke("def broken(")
        assert "Error" in result

    def test_timeout_guard(self):
        # Infinite loop should be killed
        result = run_python_snippet.invoke("while True: pass")
        assert "timed out" in result.lower()

    def test_no_output(self):
        result = run_python_snippet.invoke("x = 1")
        assert result == "(no output)"


class TestFormatStructuredOutput:
    def test_valid_json_pretty_printed(self):
        result = format_structured_output.invoke('{"score": 8, "label": "correct"}')
        assert '"score": 8' in result
        assert '"label": "correct"' in result

    def test_plain_text_becomes_bullets(self):
        result = format_structured_output.invoke("first point\nsecond point\nthird point")
        assert "- first point" in result
        assert "- second point" in result

    def test_empty_input(self):
        result = format_structured_output.invoke("")
        assert isinstance(result, str)


class TestPromptTemplates:
    def test_all_prompts_loadable(self):
        from prompts.templates import get_prompt, PROMPT_REGISTRY
        for name in PROMPT_REGISTRY:
            prompt = get_prompt(name)
            assert prompt is not None

    def test_unknown_prompt_raises(self):
        from prompts.templates import get_prompt
        with pytest.raises(KeyError):
            get_prompt("nonexistent_prompt_xyz")

    def test_prompt_versions_tracked(self):
        from prompts.templates import PROMPT_REGISTRY
        assert "system_developer_assistant" in PROMPT_REGISTRY
        assert PROMPT_REGISTRY["system_developer_assistant"].startswith("v")
