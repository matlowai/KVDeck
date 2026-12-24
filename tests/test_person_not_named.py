"""What a stranger sees and hears does not call them by the name of the program's author."""

from pathlib import Path

from kvlink.chimera.chimerad import build_voice_greeting_llm_request

ROOT = Path(__file__).resolve().parents[1]


def test_the_greeting_and_the_cockpit_do_not_call_the_person_by_the_authors_name():
    for url in ("http://127.0.0.1:9", "http://127.0.0.1:9/generate"):
        assert "Dylan" not in str(build_voice_greeting_llm_request(target_base_url=url)[1])
    cockpit = (ROOT / "studio_v2/modules/cockpit_console.js").read_text(encoding="utf-8")
    assert "Dylan" not in cockpit and cockpit.count("Waiting for you") == 2
