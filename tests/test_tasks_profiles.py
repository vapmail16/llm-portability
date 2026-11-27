from pathlib import Path

import pytest
from jinja2 import UndefinedError

from llmport.adapters import FakeAdapter, LiteLLMAdapter, build_adapter, generation_params
from llmport.profiles import Profile, build_messages, load_profile, render
from llmport.tasks import Task, load_task

EXAMPLE = Path(__file__).parents[1] / "examples" / "loan_terms"


def test_example_task_loads():
    task = load_task(EXAMPLE / "task.yaml")
    assert task.name == "extract_loan_terms"
    assert "maturity_date" in task.critical_fields
    assert len(task.fields) == 8


def test_critical_field_must_exist_in_schema():
    with pytest.raises(ValueError, match="critical_fields"):
        Task(name="t", output_schema={"type": "object", "properties": {}}, critical_fields=["x"])


def test_invalid_schema_is_rejected():
    with pytest.raises(ValueError, match="not a valid JSON Schema"):
        Task(name="t", output_schema={"type": "nonsense"})


def test_profile_reads_prompt_files_relative_to_itself():
    profile = load_profile(EXAMPLE / "profiles" / "openai.yaml")
    assert profile.base_dir == EXAMPLE / "profiles"
    assert "JSON Schema" in profile.prompt.system
    assert "{{ document_text }}" in profile.prompt.user_template
    assert profile.model.litellm_name == "openai/gpt-4.1-mini"


def test_missing_prompt_file_is_an_error(tmp_path):
    (tmp_path / "p.yaml").write_text(
        "profile_id: p\ntask: t\nmodel: {provider: openai, id: m}\n"
        "prompt: {system: missing.md, user_template: 'inline {{ x }}'}\n"
    )
    with pytest.raises(FileNotFoundError, match="missing.md"):
        load_profile(tmp_path / "p.yaml")


def test_render_fails_on_undefined_variables():
    assert render("hi {{ name }}", {"name": "a"}) == "hi a"
    with pytest.raises(UndefinedError):
        render("hi {{ name }}", {})


def test_build_messages_puts_schema_in_system_and_input_in_user():
    task = load_task(EXAMPLE / "task.yaml")
    profile = load_profile(EXAMPLE / "profiles" / "fake.yaml")
    system, user = build_messages(task, profile, {"document_text": "DOC-123"})
    assert system.role == "system" and '"borrower_name"' in system.content
    assert user.role == "user" and "DOC-123" in user.content


def test_adapter_factory():
    fake = load_profile(EXAMPLE / "profiles" / "fake.yaml")
    assert isinstance(build_adapter(fake), FakeAdapter)
    assert generation_params(fake) == {}  # the responder is adapter config, not a model param

    openai = load_profile(EXAMPLE / "profiles" / "openai.yaml")
    assert isinstance(build_adapter(openai), LiteLLMAdapter)
    assert generation_params(openai) == {"temperature": 0, "max_tokens": 800}


def test_fake_provider_needs_a_responder():
    profile = Profile.model_validate(
        {
            "profile_id": "p",
            "task": "t",
            "model": {"provider": "fake", "id": "x"},
            "prompt": {"system": "s", "user_template": "u"},
        }
    )
    with pytest.raises(ValueError, match="responder"):
        build_adapter(profile)
