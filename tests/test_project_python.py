"""A command in the person's project gets the Python that a new terminal there would have, never the one KVDeck runs in. CPU only, no network."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from kvlink import project_python as pp
from kvlink.os_core.footprint_memoizer import parse_memoizable_pytest_command
from test_undo_of_a_run import call, kernel, run  # noqa: F401


def env_at(place: Path, *also: str, conda: bool = False) -> Path:
    """What `python -m venv` leaves, as far as anybody looks at it."""
    (place / "bin").mkdir(parents=True)
    for name in ("python", *also):
        (place / "bin" / name).write_text("#!/bin/sh\necho " + str(place) + "\n")
        (place / "bin" / name).chmod(0o755)
    (place / "conda-meta").mkdir() if conda else (place / "pyvenv.cfg").write_text("home = /usr/bin\n")
    return place


@pytest.fixture
def world(tmp_path, monkeypatch):
    """KVDeck is installed as the README says: in ~/kvdeck, switched on, and started for a project."""
    ours, project, system = env_at(tmp_path / "kvdeck"), tmp_path / "shop", tmp_path / "usr"
    project.mkdir()
    (system / "bin").mkdir(parents=True)
    (system / "bin" / "python").write_text("#!/bin/sh\necho system\n")
    (system / "bin" / "python").chmod(0o755)
    monkeypatch.setattr(sys, "prefix", str(ours))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    env = {"HOME": str(tmp_path), "PATH": f"{ours}/bin:{system}/bin:/usr/bin:/bin", "VIRTUAL_ENV": str(ours), "VIRTUAL_ENV_PROMPT": "(kvdeck)", "LANG": "C"}
    for name in ("PATH", "VIRTUAL_ENV", "HOME"):
        monkeypatch.setenv(name, env[name])
    for name in ("CONDA_PREFIX", "CONDA_DEFAULT_ENV", "CONDA_EXE", "POETRY_CACHE_DIR", "POETRY_VIRTUALENVS_PATH"):
        monkeypatch.delenv(name, raising=False)
    return ours, project, env


# --- what leaves the surroundings, and what stays ---


def test_kvdecks_own_environment_goes(world) -> None:
    ours, project, env = world
    got = pp.surroundings(project, env)
    assert got == {"HOME": env["HOME"], "PATH": env["PATH"].split(":", 1)[1], "LANG": "C"}
    assert env["VIRTUAL_ENV"]  # what came in is not changed
    behind = {**env, "PATH": f"/usr/bin:{ours}/bin/:/bin", "VIRTUAL_ENV": ""}  # started by its path, and named in another place
    assert pp.surroundings(project, behind)["PATH"] == "/usr/bin:/bin"


def test_an_environment_that_the_person_has_switched_on_stays(world, tmp_path) -> None:
    ours, project, env = world
    theirs = env_at(tmp_path / "ml")
    got = pp.surroundings(project, {**env, "VIRTUAL_ENV": str(theirs), "PATH": f"{theirs}/bin:{ours}/bin:/usr/bin"})
    assert got["VIRTUAL_ENV"] == str(theirs) and got["PATH"] == f"{theirs}/bin:/usr/bin"


def test_kvdeck_in_the_environment_of_the_project_changes_nothing(world, monkeypatch) -> None:
    _, project, _ = world
    own = env_at(project / ".venv")
    monkeypatch.setattr(sys, "prefix", str(own))
    env = {"PATH": f"{own}/bin:/usr/bin", "VIRTUAL_ENV": str(own)}
    assert pp.surroundings(project, env) == env and pp.line(project) == ""


def test_without_an_environment_nothing_changes(world, monkeypatch) -> None:
    _, project, env = world
    monkeypatch.setattr(sys, "base_prefix", sys.prefix)
    assert pp.surroundings(project, env) == env


def test_conda_puts_its_first_environment_in_the_place(world, monkeypatch, tmp_path) -> None:
    _, project, _ = world
    base, ours = env_at(tmp_path / "miniconda3", "conda", conda=True), env_at(tmp_path / "miniconda3/envs/kvdeck", conda=True)
    monkeypatch.setattr(sys, "prefix", str(ours))
    monkeypatch.setattr(sys, "base_prefix", str(ours))
    env = {"PATH": f"{ours}/bin:/usr/bin", "CONDA_PREFIX": str(ours), "CONDA_DEFAULT_ENV": "kvdeck", "CONDA_EXE": f"{base}/bin/conda"}
    assert pp.surroundings(project, env) == {"PATH": f"{base}/bin:/usr/bin", "CONDA_EXE": env["CONDA_EXE"]}
    monkeypatch.setattr(sys, "prefix", str(base))
    env = {"PATH": f"{base}/bin:/usr/bin", "CONDA_PREFIX": str(base), "CONDA_DEFAULT_ENV": "base", "CONDA_EXE": f"{base}/bin/conda"}
    assert pp.surroundings(project, env) == env


# --- the line for the agent ---


@pytest.mark.parametrize("name", [".venv", "venv", "env"])
def test_the_projects_python_is_named_with_the_command_that_works(world, name: str) -> None:
    _, project, _ = world
    assert pp.line(project) == ""
    env_at(project / name, "pytest")
    assert pp.line(project) == (f"This project has its own Python with its packages: {name}/bin/python (tests: {name}/bin/python -m pytest). "
                                "`python` alone is another one, so use this one for tests and scripts.")


def test_no_line_that_would_not_be_true(world) -> None:
    ours, project, env = world
    place = env_at(project / ".venv")
    assert "tests:" not in pp.line(project)  # no pytest there
    assert pp.line(project, {**env, "PATH": f"{place}/bin:/usr/bin", "VIRTUAL_ENV": str(place)}) == ""  # it is the one that `python` starts
    assert pp.line(project, {**env, "VIRTUAL_ENV": "/somewhere/else"}) == ""  # the person has chosen another one
    (place / "bin" / "python").unlink()
    (place / "bin" / "python").symlink_to("/no/such/python")  # a folder that came from another computer
    assert pp.line(project) == ""
    assert "There is no `python` alone" in pp.line(env_at(project / "sub" / ".venv").parent, {**env, "VIRTUAL_ENV": "", "PATH": "/nowhere"})


def test_poetry_and_conda_are_found_where_they_keep_them(world, tmp_path) -> None:
    _, project, _ = world
    (project / "pyproject.toml").write_text('[tool.poetry]\nversion = "1"\nname = "My.Shop"\n')
    mark = base64.urlsafe_b64encode(hashlib.sha256(str(project.resolve()).encode()).digest()).decode()[:8]
    place = env_at(tmp_path / f".cache/pypoetry/virtualenvs/my-shop-{mark}-py3.12", "pytest")
    env_at(tmp_path / ".cache/pypoetry/virtualenvs/my-shop-AAAAAAAA-py3.12")
    assert pp.of_project(project) == place / "bin/python" and f"{place}/bin/python -m pytest" in pp.line(project)
    env_at(tmp_path / f".cache/pypoetry/virtualenvs/my-shop-{mark}-py3.13")
    assert pp.of_project(project) is None  # one of two: nobody can tell which
    (project / "environment.yml").write_text("name: shop-env\ndependencies: []\n")
    place = env_at(tmp_path / "miniforge3/envs/shop-env", conda=True)
    assert pp.of_project(project) == place / "bin/python"


# --- where the commands start ---


def test_every_command_of_the_agent_and_the_terminal(world, kernel, monkeypatch) -> None:  # noqa: F811
    ours, _, env = world
    env_at(kernel.workspace_root / ".venv", "pytest")
    for name in ("PATH", "VIRTUAL_ENV"):
        monkeypatch.setenv(name, env[name])
    heard, stream = [], kernel.adapter.stream_completion
    kernel.adapter.stream_completion = lambda *a, **k: (heard.append(json.dumps([str(x) for x in (a, k)])), stream(*a, **k))[1]
    run(kernel, call("run_command", command="command -v python; echo venv=[$VIRTUAL_ENV]"))
    printed = [e["raw_text"] for e in kernel.threads[kernel.active_thread_id]["turns"][-1]["receipt"]["tool_events"]][0]
    assert str(ours) not in printed and "venv=[]" in printed
    assert "This project has its own Python with its packages: .venv/bin/python" in heard[0]
    from kvlink.studio.coding_tools import _scrubbed_shell_env

    assert str(ours) not in json.dumps(_scrubbed_shell_env(kernel.workspace_root))
    term = kernel.terminals.open(cols=100, rows=20)
    try:
        inside = Path(f"/proc/{term.proc.pid}/environ").read_bytes().decode()
        assert str(ours) not in inside
    finally:
        kernel.terminals.close_all() if hasattr(kernel.terminals, "close_all") else term.close()


def test_the_terminal_chat_too(world) -> None:
    from kvlink.os_core import tools

    ours, project, _ = world
    kit = next(v for v in vars(tools).values() if isinstance(v, type) and hasattr(v, "_run_streaming_bash"))
    assert "project_python.surroundings(self.workspace_root)" in __import__("inspect").getsource(kit)
    (project / "test_a.py").write_text("def test_a(): pass\n")
    assert parse_memoizable_pytest_command("pytest test_a.py", project) is None  # no pytest there: the shell says so, not KVDeck's own pytest
    parsed = parse_memoizable_pytest_command("python -m pytest test_a.py", project)
    assert parsed and str(ours) not in str(parsed["python_bin"])


# --- made for KVDeck, or shared with it ---


def installed(place: Path, **packages: str) -> Path:
    """The records that pip leaves: a name, and what it needs."""
    site = place / "lib/python3.12/site-packages"
    site.mkdir(parents=True, exist_ok=True)
    for name, needs in packages.items():
        (site / f"{name}-1.0.dist-info").mkdir()
        lines = "".join(f"Requires-Dist: {n}\n" for n in needs.split("|") if n)
        (site / f"{name}-1.0.dist-info" / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n{lines}")
    return site


KVDECK = 'torch>=2.3.0; extra == "transformers"|pytest>=8.0.0; extra == "dev"'


def test_an_environment_with_kvdeck_and_its_needs_alone_goes(world, monkeypatch) -> None:
    ours, project, env = world
    site = installed(ours, pip="", setuptools="", wheel="", kvlink=KVDECK, torch="typing_extensions>=4|sympy", Typing_Extensions="", sympy="mpmath[tests]<2", mpmath="", pytest="pluggy")
    monkeypatch.syspath_prepend(str(site))
    assert pp.others_in(str(ours)) == () and "VIRTUAL_ENV" not in pp.surroundings(project, env)


def test_an_environment_that_is_shared_with_the_persons_packages_stays(world, monkeypatch) -> None:
    ours, project, env = world
    monkeypatch.syspath_prepend(str(installed(ours, pip="", kvlink=KVDECK, torch="", pandas="numpy")))
    assert pp.others_in(str(ours)) == ("pandas",) and pp.surroundings(project, env) == env
    assert pp.line(project) == ""
    env_at(project / ".venv", "pytest")  # and with a Python of its own the project's is named all the same
    assert ".venv/bin/python -m pytest" in pp.line(project)


def test_the_way_of_the_readme_with_a_kvdeck_that_is_worked_on(tmp_path) -> None:
    """A real environment and a real `pip install -e` record, asked by its own Python."""
    root, ours, project = Path(__file__).resolve().parents[1], tmp_path / "kvdeck", tmp_path / "shop"
    project.mkdir()
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(ours)], check=True)
    site = next(ours.glob("lib/python*/site-packages"))
    (site / "__editable__.kvlink-0.5.1.pth").write_text(f"{root}\n")
    (site / "kvlink-0.5.1.dist-info").mkdir()
    (site / "kvlink-0.5.1.dist-info" / "METADATA").write_text("Metadata-Version: 2.4\nName: kvlink\nVersion: 0.5.1\n")
    env = {"PATH": f"{ours}/bin:/usr/bin:/bin", "VIRTUAL_ENV": str(ours), "HOME": str(tmp_path)}

    def asked() -> dict[str, str]:
        code = "import json, sys; from kvlink import project_python as p; print(json.dumps(p.surroundings(sys.argv[1])))"
        return json.loads(subprocess.run([str(ours / "bin/python"), "-c", code, str(project)], env=env, cwd=project, check=True, capture_output=True, text=True).stdout)

    assert asked()["PATH"] == "/usr/bin:/bin" and "VIRTUAL_ENV" not in asked()
    (site / "pandas-2.dist-info").mkdir()
    (site / "pandas-2.dist-info" / "METADATA").write_text("Metadata-Version: 2.1\nName: pandas\nVersion: 2\n")
    assert asked()["PATH"] == env["PATH"] and asked()["VIRTUAL_ENV"] == str(ours)


# --- KVDeck's own commands go on working ---


def test_kvdeck_is_still_found_and_brings_no_python_along(world, monkeypatch, tmp_path) -> None:
    """On a computer that has `python3` alone, `python` must not become KVDeck's again."""
    ours, project, env = world
    for name in ("kvdeck", "kvlink-studio", "pip", "pytest", "python3"):
        (ours / "bin" / name).write_text(f"#!/bin/sh\necho {name} of kvdeck\n")
        (ours / "bin" / name).chmod(0o755)
    monkeypatch.setattr(pp, "_names", lambda: ("kvdeck", "kvlink-studio", "not-installed"))
    few = tmp_path / "few"
    few.mkdir()
    (few / "python3").symlink_to("/usr/bin/python3")
    env["PATH"] = f"{ours}/bin:{few}"
    path = pp.surroundings(project, env)["PATH"]
    first, place = path.split(":")
    assert first == str(few) and Path(place).is_relative_to(tmp_path / ".config/kvdeck") and sorted(os.listdir(place)) == ["kvdeck", "kvlink-studio"]
    assert subprocess.run([shutil.which("kvdeck", path=path)], capture_output=True, text=True).stdout == "kvdeck of kvdeck\n"
    assert [shutil.which(n, path=path) for n in ("python", "pip", "pytest")] == [None] * 3 and shutil.which("python3", path=path) == f"{few}/python3"
    assert "There is no `python` alone" in pp.line(env_at(project / ".venv").parent, pp.surroundings(project, env))

    (few / "kvdeck").write_text("#!/bin/sh\n")  # the person has one of their own
    (few / "kvdeck").chmod(0o755)
    assert shutil.which("kvdeck", path=path) == f"{few}/kvdeck"


def test_the_links_are_made_anew_and_a_home_that_cannot_be_written_stops_nothing(world, monkeypatch, tmp_path) -> None:
    ours, project, env = world
    (ours / "bin/kvdeck").write_text("#!/bin/sh\n")
    monkeypatch.setattr(pp, "_names", lambda: ("kvdeck",))
    link = Path(pp.surroundings(project, env)["PATH"].split(":")[-1]) / "kvdeck"
    link.unlink()
    link.symlink_to("/bin/false")
    pp.surroundings(project, env)
    assert os.readlink(link) == f"{ours}/bin/kvdeck"
    link.unlink()
    pp.surroundings(project, env)
    assert os.readlink(link) == f"{ours}/bin/kvdeck" and os.listdir(link.parent) == ["kvdeck"]
    (tmp_path / "file").write_text("")
    assert pp.surroundings(project, {**env, "HOME": str(tmp_path / "file")})["PATH"] == env["PATH"].split(":", 1)[1]


def test_the_commands_are_those_of_the_project_file() -> None:
    import tomllib

    scripts = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]["scripts"]
    pp._names.cache_clear()
    assert "kvdeck" in scripts and set(pp._names()) <= set(scripts)  # nothing at all where KVDeck runs from its folder without an installation


def test_a_package_for_the_whole_computer_is_still_asked_about(world, tmp_path) -> None:
    """The automatic mode took KVDeck's environment for one of the project. The command does not run in it any more."""
    from kvlink.studio.ordinary_harm import harm

    _, project, _ = world
    assert harm("pip install flask", project) and harm("python -m pip install flask", project)
    assert not harm(".venv/bin/pip install flask", project)


def test_the_agent_of_the_terminal_hears_it_too(world) -> None:
    from kvlink.os_core.runtime import KVOSRuntime
    from test_limits_terminal import Model

    _, project, _ = world
    env_at(project / ".venv", "pytest")
    said = pp.line(project)
    for how, times in (({}, 1), ({"excluded_tools": ["bash"]}, 0)):
        rt = KVOSRuntime(project, Model(["Yes."]), offline=True, enable_time_machine=False, no_session=True, **how)
        try:
            orders = rt.agent_loop.format_tool_schema_prompt()
            assert said and orders.count(said) == times
            (project / ".venv/bin/python").rename(project / ".venv/bin/away")  # looked up once: the beginning stays what the server has stored
            assert rt.agent_loop.format_tool_schema_prompt() == orders
        finally:
            rt.close()
            (project / ".venv/bin/away").rename(project / ".venv/bin/python")
