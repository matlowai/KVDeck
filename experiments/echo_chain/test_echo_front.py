"""PYTHONDONTWRITEBYTECODE=1 python3 test_echo_front.py   or pytest. No model, no server, no tokenizer."""
import time

import echo_front as E

MAIL = '### FILE: app/mail.py\n"""Sends letters."""\nimport os\nimport smtplib\n\nBUILD_LABEL = "AB-11111"\nLIMIT = 40\n\ndef send(to, text):\n    with smtplib.SMTP("localhost") as s:\n        s.sendmail("me", to, text)\n\ndef tidy(box):\n    box.sort()\n\ndef last_one(box):\n    return box[-1]\n\nclass Box:\n    size: int = 12\n\n    def service_key(self) -> str:\n        return "KM-1"\n# x x x x\n'
AREA = '### FILE: app/geo.py\n"""Areas."""\nimport os\nfrom math import pi\n\nBUILD_LABEL = "CD-22222"\n\ndef area(r):\n    return pi * r ** 2\n\nclass Shape:\n    size: int = 7\n\n    def service_key(self) -> str:\n        return "GR-2"\n# x x\n'
NOTES = "### FILE: notes/day.md\n# Notes of the day\n\nThe office opens at 9 and closes at 17.\n"


def conf(name, port):
    return f'### FILE: conf/{name}.json\n{{\n  "port": {port},\n  "workers": 4,\n  "region": "{name}",\n  "retry_limit": 3\n}}\n'


def lines(text):
    return [line for line in text.split("\n") if line.strip()]


def test_first_file_stands_alone():
    assert E.shown([], MAIL) == [] and E.echo("TOP\n", [], MAIL) == "TOP\n"


def test_title_and_lines_that_look_alike():
    (front,) = E.shown([MAIL], AREA)
    assert lines(front)[0] == "### FILE: app/mail.py"
    assert "import os" in front and 'BUILD_LABEL = "AB-11111"' in front and "    size: int = 12" in front
    assert "smtplib.SMTP" not in front and "sendmail" not in front and "Sends letters" not in front and "x x" not in front


def test_first_two_lines_of_a_kind():
    (front,) = E.shown([MAIL], AREA)
    assert "def send(to, text):" in front and "def tidy(box):" in front and "def last_one" not in front


def test_a_line_comes_with_its_class():
    (front,) = E.shown([MAIL], AREA)
    assert front.index("class Box:") < front.index("size: int") < front.index("def service_key")


def test_no_mark_where_lines_are_left_out():
    assert "..." not in E.shown([MAIL], AREA)[0] and "\n\n\n" not in E.shown([MAIL], AREA)[0]


def test_unlike_file_leaves_its_title():
    assert lines(E.shown([MAIL], NOTES)[0]) == ["### FILE: app/mail.py"]


def test_shared_passages_stay_out():
    text = "### FILE: {}.md\n# House rules\n\nThese rules are for everyone.\n\nGreet people within a minute.\n\nClean the tables twice a day.\n\nRefunds are possible for {} days.\n"
    assert lines(E.shown([text.format("a", 30)], text.format("b", 90))[0]) == ["### FILE: a.md", "Refunds are possible for 30 days."]
    code = "### FILE: {}.py\nimport os\nimport sys\nimport json\n\nPORT = {}\n"
    assert lines(E.shown([code.format("a", 80)], code.format("b", 90))[0]) == ["### FILE: a.py", "PORT = 80"]


def test_a_moved_passage_stays_out_too():
    one = "### FILE: a.py\nimport os\nimport sys\nimport json\n\ndef load(x):\n    y = json.loads(x)\n    z = y.pop('a')\n    return z\n"
    two = "### FILE: b.py\nNAME = 3\n\ndef load(x):\n    y = json.loads(x)\n    z = y.pop('a')\n    return z\n"
    assert "json.loads" not in E.shown([one], two)[0] and "import os" in E.shown([one], two)[0]


def test_two_equal_lines_are_no_passage():
    code = "### FILE: {}.py\nimport os\nimport sys\n\nPORT = {}\n"
    assert lines(E.shown([code.format("a", 80)], code.format("b", 90))[0]) == ["### FILE: a.py", "import os", "import sys", "PORT = 80"]


def test_every_look_alike_shows_the_lines_that_differ():
    files = [conf(f"n{i}", 80 + i) for i in range(7)]
    front = E.shown(files[:6], files[6])
    assert len(front) == 6 and all(f'"port": {80 + i},' in s and f'"region": "n{i}"' in s and s.startswith(f"### FILE: conf/n{i}.json\n") for i, s in enumerate(front))


def test_equal_files_leave_their_title():
    assert lines(E.shown([MAIL], MAIL.replace("mail.py", "copy.py"))[0]) == ["### FILE: app/mail.py"]


def test_what_changes_a_front():
    assert E.shown([MAIL.replace("Sends letters", "Sends mail")], AREA) == E.shown([MAIL], AREA)
    assert E.shown([MAIL.replace("AB-11111", "AB-99999")], AREA) != E.shown([MAIL], AREA)
    assert E.shown([MAIL], AREA.replace("CD-22222", "CD-33333")) == E.shown([MAIL], AREA)


def test_usual_lines_are_shown_to_a_file_that_lacks_them():
    files = [f"### FILE: a{i}.py\nimport os\nimport mod{w}\n\nlogger = make(__name__)\n\ndef {w}(x):\n    return x.{w}\n" for i, w in enumerate(("load", "save", "sort"))]
    mine = "### FILE: b.py\n\ndef run(x):\n    return dumps(x)\n"
    front = "".join(E.shown(files, mine))
    assert front.count("import os") == 3 and front.count("logger = make(__name__)") == 3
    assert "import modload" not in front
    assert "import os" not in "".join(E.shown(files, NOTES))


def test_closing_line_stays():
    files = [f'=== FILE F_{i}: a{i}.py ===\nSTAMP_{i} = "Q-{i}"\n{w}(1)\n{w}(2, 3)\nx{i} = {w}()\n\n=== END FILE F_{i} ===\n' for i, w in enumerate(("load", "save"))]
    front = lines(E.shown(files[:1], files[1])[0])
    assert front[0] == "=== FILE F_0: a0.py ===" and front[-1] == "=== END FILE F_0 ===" and 'STAMP_0 = "Q-0"' in front


def test_whole_pages_is_used_for_every_piece():
    pad = lambda text: text + "#pad\n"
    front = E.echo("TOP\n", [MAIL, conf("a", 1)], AREA, pad)
    assert front.startswith("TOP\n### FILE: app/mail.py\n") and front.endswith("#pad\n") and front.count("#pad\n") == 2


def test_left_in_front():
    left = E.left_in_front([MAIL, NOTES], AREA)
    assert list(left) == [0, 1] and left[1] == ["### FILE: notes/day.md"] and 'BUILD_LABEL = "AB-11111"' in left[0]


def test_long_files_are_cut():
    big = "### FILE: a.py\n" + "".join(f"value_{i} = {i}\nother{i}()\nmore{i}()\n" for i in range(3000))
    mine = "### FILE: b.py\n" + "".join(f"value_{i} = {i + 5}\n" for i in range(50))
    assert len(E.shown([big], mine)[0]) <= E.MOST + 100


def test_odd_input():
    for text in ("", "\n", "x", "### FILE: ", "no title\nat all", "\u00e4\u00f6 \u4f60\u597d", "a" * 50000, "### FILE: x.md\r\n# Hi\r\n"):
        for other in (text, MAIL, NOTES):
            assert len(E.shown([text], other)) == 1 and len(E.shown([text, other], text)) == 2


def test_whole_project_at_once():
    files = [MAIL, AREA, NOTES, conf("a", 1), conf("b", 2)]
    assert E.fronts_of(files) == [E.shown(files[:k], files[k]) for k in range(5)]


def test_speed():
    big = [f"### FILE: m{i}.py\n" + "".join(f"def f{i}_{j}(x):\n    return x + {j}\n\n" for j in range(1500)) for i in range(24)]
    start = time.time()
    E.shown(big[:23], big[23])
    assert time.time() - start < 5


if __name__ == "__main__":
    tests = [f for name, f in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("ok", test.__name__)
    print(len(tests), "tests passed")
