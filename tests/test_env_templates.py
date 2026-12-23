"""`.env.example` is made to be read. `.env` is not."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvlink.studio.guardrails import AccessDeniedByGuardrail
from kvlink.studio.kernel import StudioKernel
from test_less_annoying import asked, make, write  # noqa: F401

READ = (".env.example", "app/.env.sample", ".env.template", "app/.ENV.dist")
HIDDEN = (".env", ".env.local", "app/.env", ".env.production", ".env.example.local", ".env.example.bak", "my.env.example/../.env", ".envrc", "secrets/.env.example", ".env.example/x")


@pytest.mark.parametrize("name", READ)
def test_a_template_is_read(make, name: str) -> None:
    k: StudioKernel = make()
    (k.workspace_root / name).parent.mkdir(exist_ok=True)
    (k.workspace_root / name).write_text("MODE_WORD=\n")
    assert k.model_may_see(name) and "MODE_WORD" in k.read_for_model(name)[0]
    assert "notice" not in k.mount_file(name) and "MODE_WORD" in asked(k)


@pytest.mark.parametrize("name", HIDDEN)
def test_the_rest_stays_hidden(make, name: str) -> None:
    assert not make().model_may_see(name)


def test_the_person_can_hide_a_template(make) -> None:
    for rules in ({"locked_paths": [".env.example"]}, {"rules": [{"pattern": ".env*", "mode": "deny"}]}, {"rules": [{"pattern": "**/*.example", "mode": "deny", "reason": "mine"}]}):
        k = make(rules=rules)
        assert not k.model_may_see(".env.example"), rules


def test_a_template_that_is_a_link_to_the_real_one(make) -> None:
    k = make()
    (k.workspace_root / ".env.sample").symlink_to(k.workspace_root / ".env")
    assert not k.model_may_see(".env.sample")
    with pytest.raises((AccessDeniedByGuardrail, FileNotFoundError)):
        k.read_for_model(".env.sample")


def test_rules_saved_in_studio_change_nothing(make) -> None:
    k = make()
    k.update_guardrails_policy(k.guardrails.get_policy(), headers={"X-Studio-Human-Token": k.guardrails.human_token})
    assert k.model_may_see(".env.example") and not k.model_may_see(".env")
    assert ".env*" in json.dumps(json.loads(Path(k.guardrails.policy_path).read_text()))
