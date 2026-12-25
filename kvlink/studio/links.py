"""Which file uses which other file of the project, read from the lines that say so: import, require, use, mod, #include, and components of Vue and Svelte by name.

Two steps, because a file is read once and the list of files changes often: `named` takes the names out of one text, `between` finds the files that
are meant. No settings of build tools are read: a short name such as "@/core/x" means the file whose path ends that way, the nearest one if there are several.
"""
from __future__ import annotations

import posixpath
import re
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

Named = Tuple[str, str]  # (kind, what is written there)

_WEB = "js mjs cjs jsx ts mts cts tsx vue svelte astro".split()
_C = "c cc cpp cxx h hh hpp hxx inl ipp tpp cu cuh cl metal m mm".split()
_JS_FROM = re.compile(r"""(?:\bfrom|\bimport|\brequire[ \t]*\(|\bimport[ \t]*\()[ \t]*["']([^"'\n]+)["']""")
_TAG = re.compile(r"<([A-Z][A-Za-z0-9]+|[a-z][a-z0-9]*(?:-[a-z0-9]+)+)\b")
_STYLE = re.compile(r"""@(?:import|use|forward)[ \t]+(?:url\()?["']([^"'\n]+)["']""")
_PY = re.compile(r"^[ \t]*(?:from[ \t]+([\w.]+)[ \t]+(?:c?import)\b[ \t]*(\([^)]*\)|[^\n#]*)|c?import[ \t]+([\w., \t]+))", re.M)
_RS_USE = re.compile(r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?use[ \t]+([^;]+);", re.M)
_RS_MOD = re.compile(r"^[ \t]*(?:pub(?:\([^)\n]*\))?[ \t]+)?mod[ \t]+(\w+)[ \t]*;", re.M)
_GO = re.compile(r"^import[ \t]+(?:\(([^)]*)\)|([^\n]*))", re.M)
_INCLUDE = re.compile(r"""^[ \t]*#[ \t]*include[ \t]*["<]([^">\n]+)[">]""", re.M)


def ending(path: str) -> str:
    return path.rpartition("/")[2].rpartition(".")[2].lower()


def _rust(use: str) -> List[str]:
    """`a::{b, c::{d, e}}` -> a::b, a::c::d, a::c::e"""
    use = re.sub(r"\s+", "", re.sub(r"//[^\n]*|\bas\s+\w+", "", use))
    out, heads, word = [], [""], ""
    for sign in use + ",":
        if sign == "{":
            heads.append(heads[-1] + word)
            word = ""
        elif sign in ",}":
            if word:
                out.append(heads[-1] + word)
            word = ""
            if sign == "}" and len(heads) > 1:
                heads.pop()
        else:
            word += sign
    return out


def named(path: str, text: str) -> List[Named]:
    e, out = ending(path), []  # type: str, List[Named]
    if e in _WEB:
        out = [("web", x) for x in _JS_FROM.findall(text)]
        if e in ("vue", "svelte", "astro"):
            out += [("tag", x) for x in _TAG.findall(text)]
    elif e in ("py", "pyi", "pyx", "pxd"):
        for frm, names, plain in _PY.findall(text):
            if frm:
                out.append(("py", frm))
                out += [("py", frm.rstrip(".") + "." * (not frm.strip(".") and len(frm)) + ("" if not frm.strip(".") else ".") + n) for n in re.findall(r"(\w+)(?:[ \t]+as[ \t]+\w+)?", names.strip("()"))]
            else:
                out += [("py", n.split()[0]) for n in plain.split(",") if n.strip()]
    elif e == "rs":
        out = [("mod", x) for x in _RS_MOD.findall(text)] + [("rs", x) for u in _RS_USE.findall(text) for x in _rust(u)]
    elif e == "go":
        out = [("go", x) for many, one in _GO.findall(text) for x in re.findall(r'"([^"\n]+)"', many or one)]
    elif e in _C:
        out = [("c", x) for x in _INCLUDE.findall(text)]
    elif e in ("css", "scss", "sass", "less"):
        out = [("web", x) for x in _STYLE.findall(text)]
    return list(dict.fromkeys(out))


class _Files:
    def __init__(self, paths: Iterable[str]) -> None:
        self.all: Set[str] = set(paths)
        self.by_name: Dict[str, List[str]] = {}
        self.by_stem: Dict[str, List[str]] = {}
        self.by_folder: Dict[str, List[str]] = {}
        self.by_two: Dict[str, List[str]] = {}
        for p in sorted(self.all):
            folder, _, name = p.rpartition("/")
            self.by_name.setdefault(name, []).append(p)
            self.by_stem.setdefault(name.partition(".")[0].replace("-", "").replace("_", "").lower(), []).append(p)
            self.by_folder.setdefault(folder, []).append(p)
            self.by_two.setdefault(p.rpartition("/")[0].rpartition("/")[2] + "/" + name, []).append(p)
            if "components/" in p and (whole := _with_folders(p)) not in self.by_stem:
                self.by_stem.setdefault(whole, []).append(p)

    def ends_with(self, tail: str, near: str) -> Optional[str]:
        """The file whose path is `tail` or ends with it; of several the one that shares most of its folders with `near`."""
        parts = tail.split("/")
        found = self.by_name.get(tail, ()) if len(parts) == 1 else [p for p in self.by_two.get("/".join(parts[-2:]), ()) if p == tail or p.endswith("/" + tail)]
        return max(found, key=lambda p: (_shared(p, near), -len(p)), default=None)

    def web(self, base: str, near: Optional[str] = None) -> Optional[str]:
        """`base` as a script names it: with its ending, without it, or a folder with an index. `near`: the path may begin anywhere."""
        base = base.strip("/") if base not in (".", "") else "index"
        stem, dot, e = base.rpartition(".")
        tries = [base] + [f"{base}.{x}" for x in _WEB + ["d.ts", "scss", "css", "json"]] + [f"{base}/index.{x}" for x in _WEB]
        if dot and e in ("js", "mjs", "cjs", "jsx"):  # TypeScript is written with the ending that it will have
            tries += [f"{stem}.{x}" for x in ("ts", "tsx", "mts", "cts")]
        for t in tries:
            if near is None:
                if t in self.all:
                    return t
            elif hit := self.ends_with(t, near):
                return hit
        return None


def _with_folders(path: str) -> str:
    """The name that some frameworks give a component: `components/common/dropdown/Item.vue` is CommonDropdownItem."""
    *folders, last = path.partition("components/")[2].lower().replace("-", "").replace("_", "").split("/")
    stem = last.partition(".")[0]
    whole = "".join(folders)
    n = next((n for n in range(min(len(whole), len(stem)), 2, -1) if whole.endswith(stem[:n])), 0)  # what the folder says already is not said twice
    return whole + stem[n:]


def _shared(a: str, b: str) -> int:
    n = 0
    for x, y in zip(a.split("/")[:-1], b.split("/")[:-1]):
        if x != y:
            break
        n += 1
    return n


def _web(files: _Files, src: str, name: str) -> Optional[str]:
    name = name.split("?")[0].split("#")[0] if not name.startswith("#") else name
    if name.startswith("."):
        return files.web(posixpath.normpath(posixpath.join(posixpath.dirname(src), name)))
    if re.match(r"[@~#$]?/", name) or name.startswith(("$lib/", "#")):
        return files.web(re.sub(r"^[@~#$]*/?", "", name), src)
    if name.startswith("@"):  # a package of the same project, by the name of its folder
        package, _, inside = name.partition("/")[2].partition("/")
        return files.web(f"{package}/{inside or 'src/index'}", src) or (None if inside else files.web(f"{package}/index", src))
    first, _, rest = name.partition("/")
    # a folder of the project that is named like the first word, as "src/core/x"; a package name alone leads nowhere
    return files.web(name, src) if rest and first not in ("node_modules", "node:") else None


def _python(files: _Files, src: str, name: str) -> Optional[str]:
    dots = len(name) - len(name.lstrip("."))
    tail = name.lstrip(".").replace(".", "/")
    if dots:
        folder = src.split("/")[:-dots]
        base = "/".join(folder + ([tail] if tail else []))
        tries = [f"{base}.py", f"{base}/__init__.py", f"{base}.pyx", f"{base}.pyi"]
        return next((t for t in tries if t in files.all), None)
    return next((hit for t in (f"{tail}.py", f"{tail}/__init__.py", f"{tail}.pyx") if tail and "/" in t and (hit := files.ends_with(t, src)) or tail and (hit := t if t in files.all else None)), None)


def _rust_file(files: _Files, src: str, name: str) -> Optional[str]:
    words = [w for w in name.split("::") if w]
    folder = posixpath.dirname(src)
    here = folder if src.endswith(("/mod.rs", "/lib.rs", "/main.rs")) else src[:-3]  # what stands below this module
    if words and words[0] == "crate":
        at = src.rfind("src/")
        base, words = (src[: at + 3] if at >= 0 else folder), words[1:]
    elif words and words[0] in ("self", "super"):
        base = here
        while words and words[0] in ("self", "super"):
            base = posixpath.dirname(base) if words[0] == "super" else base
            words = words[1:]
    elif words:  # another crate of the same project, by the name of its folder
        crate = words[0].replace("_", "-")
        roots = [p for p in files.by_name.get("lib.rs", ()) if p.split("/")[-3:-2] in ([crate], [words[0]])]
        if not roots:
            return None
        base, words = posixpath.dirname(roots[0]), words[1:]
        if not words:
            return roots[0]
    for n in range(len(words), 0, -1):
        for t in (posixpath.join(base, *words[:n]) + ".rs", posixpath.join(base, *words[:n], "mod.rs")):
            if t in files.all:
                return t
    return next((t for t in (f"{base}/lib.rs", f"{base}/mod.rs", f"{base}.rs") if t in files.all), None)


def _targets(files: _Files, src: str, kind: str, name: str) -> List[str]:
    one: Optional[str] = None
    if kind == "web":
        one = _web(files, src, name)
    elif kind == "tag":
        found = [p for p in files.by_stem.get(name.replace("-", "").lower(), ()) if ending(p) in ("vue", "svelte", "astro")]
        one = max(found, key=lambda p: (_shared(p, src), -len(p)), default=None)
    elif kind == "py":
        one = _python(files, src, name)
    elif kind == "mod":
        base = posixpath.dirname(src) if src.endswith(("/mod.rs", "/lib.rs", "/main.rs")) else src[:-3]
        one = next((t for t in (f"{base}/{name}.rs", f"{base}/{name}/mod.rs") if t in files.all), None)
    elif kind == "rs":
        one = _rust_file(files, src, name)
    elif kind == "c":
        beside = posixpath.normpath(posixpath.join(posixpath.dirname(src), name))
        one = beside if beside in files.all else files.ends_with(re.sub(r"^(\.\.?/)+", "", name), src)
    elif kind == "go":  # a package is a folder; the file in it that is named like the folder speaks for it, else all if they are few
        parts = name.split("/")
        for n in range(1, len(parts)):
            inside = [p for p in files.by_folder.get("/".join(parts[n:]), ()) if p.endswith(".go") and not p.endswith("_test.go")]
            if inside:
                own = [p for p in inside if p.endswith(f"/{parts[-1]}.go")]
                return own or (inside if len(inside) <= 4 else [])
    return [one] if one else []


def between(names: Mapping[str, Sequence[Named]], paths: Iterable[str]) -> List[Tuple[str, str]]:
    """(file, file that it uses), each pair once, and files that differ only in their ending (`grid.h`, `grid.cpp`). `names`: what `named` found in each file."""
    files, out = _Files(paths), []  # type: _Files, List[Tuple[str, str]]
    for src, wanted in names.items():
        out += [(src, t) for t in dict.fromkeys(t for kind, name in wanted for t in _targets(files, src, kind, name)) if t != src]
    beside: Dict[str, List[str]] = {}
    for p in files.all:
        beside.setdefault(posixpath.splitext(p)[0], []).append(p)
    out += [(a, b) for same in beside.values() if len(same) < 6 for a in sorted(same) for b in sorted(same) if a < b]  # more are no pair but a series
    return list(dict.fromkeys(out))
