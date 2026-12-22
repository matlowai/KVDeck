"""python3 test_echo_front.py   or pytest. No model, no server, no tokenizer."""
import time

import echo_front as E

MAIL = '### FILE: app/mail.py\n"""Sends letters."""\nimport os\nimport smtplib\n\nBUILD_LABEL = "AB-11111"\nLIMIT = 40\n\ndef send(to, text):\n    with smtplib.SMTP("localhost") as s:\n        s.sendmail("me", to, text)\n        s.quit()\n        log.info("sent")\n\ndef tidy(box):\n    box.sort()\n    box.close()\n\ndef last_one(box):\n    return box[-1]\n\nclass Box:\n    size: int = 12\n\n    def service_key(self) -> str:\n        return "KM-1"\n# x x x x\n'
AREA = '### FILE: app/geo.py\n"""Areas."""\nimport os\nfrom math import pi\n\nBUILD_LABEL = "CD-22222"\n\ndef area(r):\n    return pi * r ** 2\n\nclass Shape:\n    size: int = 7\n\n    def service_key(self) -> str:\n        return "GR-2"\n# x x\n'
NOTES = "### FILE: notes/day.md\n# Notes of the day\n\nThe office opens at 9 and closes at 17.\n"


def conf(name, port):
    return f'### FILE: conf/{name}.json\n{{\n  "port": {port},\n  "workers": 4,\n  "region": "{name}",\n  "retry_limit": 3\n}}\n'


def site(name, who, room):
    return f"### FILE: sites/{name}.yaml\nservice: site\nmaintainer: {who}\nstorage:\n  room: {room}\n  driver: local\nrestart: always\n"


def twin(name, tag):
    return f'### FILE: settings_{name}.py\n' + "".join(f"def step_{i}(value):\n    return value + {i}\n\n" for i in range(12)) + f'TAG = "{tag}"\n'


def lines(text):
    return [line for line in text.split("\n") if line.strip()]


# --- unlike files


def test_first_file_stands_alone():
    assert E.shown([], MAIL) == [] and E.echo("TOP\n", [], MAIL) == "TOP\n" and E.by_reference({}, MAIL) == []


def test_title_and_lines_that_look_alike():
    (front,) = E.shown([MAIL], AREA)
    assert E.by_reference({1: MAIL}, AREA) == [] and lines(front)[0] == "### FILE: app/mail.py"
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


def test_shared_passage_of_unlike_files_stays_out():
    helper = "def load(x):\n    y = json.loads(x)\n    z = y.pop('a')\n    return z\n"
    one = "### FILE: a.py\nimport json\n\nclass Tree:\n    def grow(self, water):\n        self.height += water\n        self.leaves.append(Leaf(water))\n\n    def fall(self):\n        self.height = 0\n        self.leaves.clear()\n\n" + helper
    two = "### FILE: b.py\nimport json\n\n" + helper + "\nprint(load('{}'))\n"
    assert "json.loads" not in E.shown([one], two)[0] and "import json" in E.shown([one], two)[0]


def test_usual_lines_are_shown_to_a_file_that_lacks_them():
    files = [f"### FILE: a{i}.py\nimport os\nimport mod{w}\n\nlogger = make(__name__)\n\ndef {w}(x):\n    return x.{w}\n" for i, w in enumerate(("load", "save", "sort"))]
    front = "".join(E.shown(files, "### FILE: b.py\n\ndef run(x):\n    return dumps(x)\n"))
    assert front.count("import os") == 3 and front.count("logger = make(__name__)") == 3 and "import modload" not in front
    assert "import os" not in "".join(E.shown(files, NOTES))


def test_what_changes_a_front():
    assert E.shown([MAIL.replace("Sends letters", "Sends mail")], AREA) == E.shown([MAIL], AREA)
    assert E.shown([MAIL.replace("AB-11111", "AB-99999")], AREA) != E.shown([MAIL], AREA)
    assert E.shown([MAIL], AREA.replace("CD-22222", "CD-33333")) == E.shown([MAIL], AREA)


# --- near twins


def test_near_twins_stand_whole_the_latest_three():
    files = [twin(f"n{i}", f"AB-{i}") for i in range(6)]
    front = E.shown(files[:5], files[5])
    assert front[2:] == files[2:5]
    assert lines(front[0]) == ["### FILE: settings_n0.py", 'TAG = "AB-0"']


def test_the_nearest_twin_goes_first():
    exact = twin("old", "AB-1")
    others = [twin(f"s{i}", f"AB-{i}").replace("value + 3", "value - 3") for i in range(2, 6)]
    assert exact in E.shown([exact, *others], twin("new", "AB-9"))


SHEET = "Greet people within a minute, even when the queue is long. A guest who is unhappy can have the money back within {} days when they bring the receipt with the date on it."


def sheet(name, days, hour):
    return f"### FILE: rules/{name}.md\n# House rules\n\n{SHEET.format(days)}\n\nMusic is allowed until {hour} in the evening, and it should be quiet enough that two people can talk without leaning in.\n\nThe last order is taken at half past five.\n"


def test_sheets_with_the_same_paragraphs_are_near_twins():
    a, b = sheet("blue", 30, "nine"), sheet("amber", 60, "eleven")
    assert E.shown([a], b) == [a] and E.shown([MAIL], b) != [MAIL]
    same = references("ab", [a, b])
    assert E.repairs({"a": a, "b": b}, same) == [] and E.repairs({"b": b}, same) == ["b"]
    assert E.repairs({"a": a.replace(" 30 ", " 45 "), "b": b}, same) == []  # words that the two never shared
    assert E.repairs({"a": a.replace("leaning in", "shouting"), "b": b}, same) == ["b"]  # words inside a long line that both had
    assert E.repairs({"a": a.replace("The last order is taken", "No order is taken"), "b": b}, same) == ["b"]


def test_without_twins_nothing_stands_whole():
    files = [twin(f"n{i}", f"AB-{i}") for i in range(3)]
    assert E.by_reference(dict(enumerate(files[:2])), files[2], twins=0) == []
    assert [lines(s) for s in E.shown(files[:2], files[2], twins=0)] == [[f"### FILE: settings_n{i}.py", f'TAG = "AB-{i}"'] for i in range(2)]


# --- files that are mostly alike


def test_every_look_alike_shows_the_lines_that_differ():
    files = [conf(f"n{i}", 80 + i) for i in range(7)]
    front = E.shown(files[:6], files[6])
    assert E.by_reference(dict(enumerate(files[:6])), files[6]) == []
    assert all(s.startswith(f"### FILE: conf/n{i}.json\n") and f'"port": {80 + i},' in s and f'"region": "n{i}"' in s for i, s in enumerate(front))


def test_values_that_are_plain_words():
    (front,) = E.shown([site("a", "Ada", "cellar")], site("b", "Bo", "attic"), twins=0)
    assert "maintainer: Ada" in front and "  room: cellar" in front


def test_quoted_values_behind_quoted_keys():
    one = '### FILE: a.json\n{\n  "region": "north",\n  "color": "red",\n  "size": 4,\n  "shape": "round",\n  "weight": 9,\n  "taste": "sweet"\n}\n'
    two = '### FILE: b.json\n{\n  "region": "south",\n  "ip": "10.0.0.1"\n}\n'
    assert '"region": "north"' in E.shown([one], two)[0] and E.shape('  "region": "north",') == E.shape('  "region": "south"')


def test_short_names_with_a_value_count():
    assert "env: prod" in E.shown(["### FILE: a.yaml\nenv: prod\nowner: Ada\nroom: cellar\ndriver: local\n"], "### FILE: b.yaml\nenv: test\n")[0]


def test_everything_on_one_line_and_tables():
    mini = '### FILE: {0}.json\n{{"service":"site","maintainer":"{1}","logging":{{"level":"info","target":"stdout"}},"restart":"always"}}\n'
    table = "### FILE: {0}.csv\nid,item,keeper,place\n1,lamp,{1},shelf\n2,drill,{1},crate\n3,radio,Ute,{2}\n"
    assert '"maintainer":"Ada"' in E.shown([mini.format("a", "Ada")], mini.format("b", "Bo"))[0]
    front = lines(E.shown([table.format("a", "Ada", "drawer")], table.format("b", "Bo", "locker"))[0])
    assert "1,lamp,Ada,shelf" in front and "3,radio,Ute,drawer" in front


# --- only what differs


def test_shared_passages_stay_out():
    text = "### FILE: {}.md\n# House rules\n\nThese rules are for everyone.\n\nGreet people within a minute.\n\nClean the tables twice a day.\n\nRefunds are possible for {} days.\n"
    assert lines(E.shown([text.format("a", 30)], text.format("b", 90), twins=0)[0]) == ["### FILE: a.md", "Refunds are possible for 30 days."]
    code = "### FILE: {}.py\nimport os\nimport sys\nimport json\n\nPORT = {}\n"
    assert lines(E.shown([code.format("a", 80)], code.format("b", 90), twins=0)[0]) == ["### FILE: a.py", "PORT = 80"]


def test_two_equal_lines_are_no_passage():
    code = "### FILE: {}.py\nimport os\nimport sys\n\nPORT = {}\n"
    assert lines(E.shown([code.format("a", 80)], code.format("b", 90), twins=0)[0]) == ["### FILE: a.py", "import os", "import sys", "PORT = 80"]


def test_long_lines_are_shown_around_what_differs():
    text = "### FILE: {}.md\nA guest who is unhappy with a cake can have the money back within {} when they bring the receipt and ask for it.\n"
    for one, two in (("30 days", "90 days"), ("two weeks", "one month")):
        (front,) = E.shown([text.format("a", one)], text.format("b", two), twins=0)
        assert lines(front)[0] == "### FILE: a.md" and one in lines(front)[1] and "A guest" not in front and "ask for it" not in front
    same = "### FILE: {}.md\nWipe the tables twice a day, first with soap and then with clear water, and dry them with a clean cloth.\n"
    assert lines(E.shown([same.format("a")], same.format("b"), twins=0)[0]) == ["### FILE: a.md", "Wipe the tables twice a day,"]


def test_equal_files_leave_their_title():
    assert lines(E.shown([MAIL], MAIL.replace("mail.py", "copy.py"), twins=0)[0]) == ["### FILE: app/mail.py"]


def test_a_look_alike_also_shows_what_the_new_file_lacks():
    extra = site("a", "Ada", "cellar") + "owner: Finn\n"
    assert "owner: Finn" in E.shown([extra], site("b", "Bo", "attic"), twins=0)[0]


# --- which bricks to compile again


def references(names, files):
    return {name: E.by_reference(dict(zip(names, files[:k])), files[k]) for k, name in enumerate(names)}


def without(names, files, gone):
    return {n: f for n, f in zip(names, files) if n not in gone}


def test_what_a_brick_holds_only_as_same_as_before():
    a, b = twin("a", "AB-1"), twin("b", "AB-2")
    mine = [line for line in b.split("\n")[1:] if line.strip()]
    assert E.by_reference({}, b) == [] and E.by_reference({1: MAIL}, AREA) == []
    assert [(mine[i], mine[j], who) for i, j, who in E.by_reference({"a": a}, b)] == [("def step_0(value):", "    return value + 11", ["a"])]


def test_repairs_after_a_removal():
    files, names = [twin(f"n{i}", f"AB-{i}") for i in range(5)], list("abcde")
    same = references(names, files)
    assert E.repairs(without(names, files, ""), same) == [] and E.repairs(without(names, files, "e"), same) == []
    assert E.repairs(without(names, files, "c"), same) == []
    assert E.repairs(without(names, files, "a"), same) == ["b"] and E.repairs(without(names, files, "ab"), same) == ["c"]


def test_after_the_repair_nothing_is_left_to_do():
    files, names = [twin(f"n{i}", f"AB-{i}") for i in range(5)], list("abcde")
    same = references(names, files) | {"b": E.by_reference({}, files[1])}
    assert E.repairs(without(names, files, "a"), same) == []


def test_an_edited_twin():
    a, b = twin("a", "AB-1"), twin("b", "AB-2")
    same = references("ab", [a, b])
    new = a.replace("value + 5\n", "value * 50\n")
    assert E.repairs({"a": new, "b": b}, same) == ["b"]
    assert E.repairs({"a": new, "b": b}, same | {"b": E.by_reference({"a": new}, b)}) == []
    assert E.repairs({"a": a.replace("AB-1", "AB-7"), "b": b}, same) == []  # a line the two never shared
    assert E.repairs({"b": b, "a": new}, same | {"a": E.by_reference({"b": b}, new)}) == ["b"]  # an edited file moves to the end


def test_an_edited_file_also_sees_the_later_ones():
    first, others = conf("a", 1).replace('"workers": 4', '"workers": 9'), [conf("b", 2), conf("c", 3)]
    front = E.echo("TOP\n", [], first, later=others)
    assert front.startswith("TOP\n### FILE: conf/b.json\n") and front.count('"workers": 4') == 2
    assert E.echo("TOP\n", others[:1], first, later=others[1:]) == front
    assert E.echo("TOP\n", [], twin("a", "AB-1"), later=[twin("b", "AB-2")]) == "TOP\n"  # a later near twin is not shown


def test_a_line_that_only_the_second_version_shared():
    one = twin("v1", "AB-1")
    two, three = (twin(f"v{i}", f"AB-{i}").replace("value + 5\n", "value * 50\n") for i in (2, 3))
    same = references("123", [one, two, three])
    assert E.repairs({"1": one, "3": three}, same) == ["3"]
    assert E.repairs({"1": one, "2": two.replace("value * 50", "value / 9"), "3": three}, same) == ["3"]
    assert E.repairs({"2": two, "3": three}, same) == ["2"] and E.repairs({"1": one, "2": two}, same) == []


def test_an_edit_that_another_twin_still_has():
    files, names = [twin(f"v{i}", f"AB-{i}") for i in range(4)], list("abcd")
    same = references(names, files)
    new = files[0].replace("value + 5\n", "value * 50\n")
    now = dict(zip(names, files)) | {"a": new}
    assert E.repairs(now, same) == ["b", "c", "d"]  # c and d would still say that a has the old line
    after = references(names, [new, *files[1:]])
    assert E.repairs(now, after) == [] and E.repairs(without(names, files, "c"), same) == []
    last = dict(zip("bcda", [*files[1:], new]))
    assert E.repairs(last, same | {"a": E.by_reference(dict(zip("bcd", files[1:])), new)}) == ["b", "c", "d"]
    assert E.repairs(last, references("bcda", list(last.values()))) == []


def test_a_passage_whose_lines_stand_elsewhere():
    one = twin("v1", "AB-1") + "\ndef other(value):\n    return value * 50\n"
    two, three = (twin(f"v{i}", f"AB-{i}").replace("value + 5\n", "value * 50\n") for i in (2, 3))
    assert E.repairs({"1": one, "3": three}, references("123", [one, two, three])) == ["3"]


def test_a_brick_of_the_chain():
    a, b, c = conf("a", 1), conf("b", 2).replace("}\n", '  "x": 1,\n  "y": 2,\n  "z": 3\n}\n'), MAIL
    both = '\ndef shared(value):\n    value = value.strip()\n    return value.lower()\n'
    one, two = NOTES + both, AREA + both
    same = {"n": [], "c": E.by_reference({"n": NOTES}, c, chain=True), "t": E.by_reference({"n": one, "c": c}, two, chain=True)}
    mine = E._File(two).pieces
    assert same["c"] == [] and [(mine[i : j + 1], who) for i, j, who in same["t"]] == [([line.strip() for line in both.strip("\n").split("\n")], ["n"])]
    assert E.repairs({"n": one, "c": c, "t": two}, same) == [] and E.repairs({"c": c, "t": two}, same) == ["t"]
    assert E.repairs({"n": NOTES, "c": c, "t": two}, same) == ["t"]
    old, new = {"a": twin("a", "AB-1")}, twin("b", "AB-2")
    assert E.by_reference({"a": a}, b) == [] and E.by_reference(old, new, chain=True) == E.by_reference(old, new)


def test_two_passages_that_overlap():
    say = lambda *numbers: "".join(f"call_number_{i}(alpha, beta, {i})\n" for i in numbers)
    one, two = "### FILE: 1.py\n" + say(1, 2, 3, 90, 91), "### FILE: 2.py\n" + say(3, 4, 5, 80, 81)
    new = "### FILE: 3.py\n" + say(1, 2, 3, 4, 5, 70, 71)
    same = {"3": E.by_reference({"1": one, "2": two}, new, chain=True)}
    assert same["3"] == [(0, 2, ["1"]), (2, 4, ["2"])] and E.repairs({"1": one, "2": two, "3": new}, same) == []
    assert E.repairs({"1": one, "3": new}, same) == ["3"] and E.repairs({"2": two, "3": new}, same) == ["3"]


def test_repairs_of_two_joined_decks():
    one, two = [twin(f"n{i}", f"AB-{i}") for i in range(3)], [twin(f"m{i}", f"CD-{i}") for i in range(3)]
    same = references("abc", one) | references("xyz", two)
    assert E.repairs(dict(zip("abcxyz", one + two)), same) == ["x"]
    assert E.repairs(dict(zip("abcxyz", one + two)), same | {"x": E.by_reference(dict(zip("abc", one)), two[0])}) == []


def test_look_alikes_that_are_no_twins_need_no_repair():
    files = [conf(f"n{i}", 80 + i) for i in range(4)]
    same = references("abcd", files)
    assert not any(same.values()) and E.repairs({"c": files[2], "d": files[3]}, same) == []


def test_unlike_files_need_no_repair():
    files = {"a": MAIL, "b": NOTES, "c": AREA, "d": conf("x", 1)}
    assert E.repairs(files, {}) == []


# --- the rest


def test_closing_line_stays():
    files = [f'=== FILE F_{i}: a{i}.py ===\nSTAMP_{i} = "Q-{i}"\n{w}(1)\n{w}(2, 3)\nx{i} = {w}()\ny{i} = {w}(4)\n\n=== END FILE F_{i} ===\n' for i, w in enumerate(("load", "save"))]
    front = lines(E.shown(files[:1], files[1], twins=0)[0])
    assert front[0] == "=== FILE F_0: a0.py ===" and front[-1] == "=== END FILE F_0 ===" and 'STAMP_0 = "Q-0"' in front


def test_whole_pages_is_used_for_every_piece():
    front = E.echo("TOP\n", [MAIL, conf("a", 1)], AREA, lambda text: text + "#pad\n")
    assert front.startswith("TOP\n### FILE: app/mail.py\n") and front.endswith("#pad\n") and front.count("#pad\n") == 2


def test_left_in_front():
    left = E.left_in_front([MAIL, NOTES], AREA)
    assert list(left) == [0, 1] and left[1] == ["### FILE: notes/day.md"] and 'BUILD_LABEL = "AB-11111"' in left[0]


def test_long_files_are_cut():
    big = "### FILE: a.py\n" + "".join(f"value_{i} = {i}\nother{i}()\nmore{i}()\n" for i in range(3000))
    mine = "### FILE: b.py\n" + "".join(f"value_{i} = {i + 5}\n" for i in range(50))
    assert len(E.shown([big], mine)[0]) <= E.MOST + 100


def test_odd_input():
    for text in ("", "\n", "x", "### FILE: ", "no title\nat all", "\u00e4\u00f6 \u4f60\u597d", "a" * 50000, "### FILE: x.md\r\n# Hi\r\n", "word " * 30000):
        for other in (text, MAIL, NOTES):
            assert len(E.shown([text], other)) == 1 and len(E.shown([text, other], text, twins=0)) == 2


def test_whole_project_at_once():
    files = [MAIL, AREA, NOTES, conf("a", 1), conf("b", 2)]
    for twins in (0, 3):
        assert E.fronts_of(files, twins) == [E.shown(files[:k], files[k], twins) for k in range(5)]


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
