"""Which files of a project Studio lists, searches and loads: source code, documents and build files, by ending or name. With the switch
`list_all_text` on, every text file (`is_listed`).

A list and not "whatever looks like text", for two reasons. Folders that a compiler fills hold thousands of small text files that
nobody wants to see. And a kind of file that nobody thought of stays out, so state files, key stores and password files (.tfvars,
.tfstate, .netrc, id_rsa, .conf, .ini, .properties) are not shown to a model by surprise. The rules of the guardrails come on top.
"""
from __future__ import annotations

import os
import re
import stat
from functools import lru_cache

TEXT_ENDINGS: frozenset[str] = frozenset(
    # documents and data that people write
    ".md .markdown .mdx .rst .adoc .txt .tex .json .toml .yaml .yml .svg "
    # Python, the web
    ".py .pyi .pyx .pxd .js .mjs .cjs .jsx .ts .mts .cts .tsx .vue .svelte .astro .css .scss .sass .less .html .htm "
    # C and its family, graphics cards, assembly
    ".c .h .cc .cpp .cxx .hh .hpp .hxx .inl .ipp .tpp .cu .cuh .cl .metal .m .mm .glsl .vert .frag .comp .hlsl .wgsl .s .asm "
    # other compiled languages
    ".rs .go .java .kt .kts .scala .groovy .cs .fs .vb .swift .dart .zig .nim .hs .ml .mli .f .for .f90 .f95 .pas .sol .sv .vhd .vhdl "
    # other scripts and query languages
    ".rb .erb .php .lua .pl .pm .r .jl .ex .exs .erl .hrl .clj .cljs .el .lisp .scm .rkt .tcl .awk .sql .graphql .gql "
    ".sh .bash .zsh .fish .ps1 .psm1 .bat .cmd "
    # how a project is built and described
    ".cmake .mk .gradle .bazel .bzl .proto .thrift .tf .hcl .nix".split()
)

# Files without an ending that say what they are, only for the list of a project.
TEXT_NAMES: frozenset[str] = frozenset(
    "Makefile makefile GNUmakefile Dockerfile Containerfile Jenkinsfile Vagrantfile Justfile justfile Rakefile Gemfile BUILD WORKSPACE "
    "LICENSE COPYING NOTICE README CHANGELOG go.mod".split()
)

_PROGRAM = frozenset(
    "asm astro awk bash bat bzl c cc cjs cl clj cljs cmake cmd comp cpp cs css cts cu cuh cxx dart el erb erl ex exs f f90 f95 fish for frag fs glsl go "
    "gql gradle graphql groovy h hcl hh hlsl hpp hrl hs hxx inl ipp java jl js jsx kt kts less lisp lua m metal mjs mk ml mli mm mts nim nix pas php pl "
    "pm proto ps1 psm1 pxd py pyi pyx r rb rkt rs s sass scala scm scss sh sol sql sv svelte swift tcl tf thrift tpp ts tsx vb vert vhd vhdl vue wgsl zig zsh".split()
)
_BESIDE = re.compile(
    r"(^|/)(tests?|__tests__|testdata|benches|benchmarks?|fixtures|evals?|vendor|vendored|third_party|third-party|3rdparty|thirdparty)/"
    r"|_test\.|\.test\.|\.spec\.|(^|/)test_|(^|/)conftest\.|\.d\.ts$"
)


def is_program(path: str) -> bool:
    """The project's own program text by its name: no test, no text, no data, nothing taken over from others."""
    return path.rpartition(".")[2].lower() in _PROGRAM and not _BESIDE.search(path)


# Data and logs can be of any size. Above this a file of an unknown kind is listed, but its text is not looked at for the list and the index: it is
# more than the largest window of a model holds (a million tokens of about 4 characters). `grep` and reading a part of it still work.
LARGEST_LOOKED_THROUGH = 4 << 20

_HOLDS_KEYS = (".tfstate", ".tfstate.backup", ".tfvars", ".tfvars.json")  # their names are in no list of secret files


@lru_cache(maxsize=1 << 16)
def _looks_like_text(path: str, _changed: int, _size: int) -> bool:
    try:
        with open(path, "rb") as f:
            return b"\0" not in f.read(8192)
    except OSError:
        return False


def is_known_kind(name: str) -> bool:
    return os.path.splitext(name)[1].lower() in TEXT_ENDINGS or name in TEXT_NAMES


def is_listed(path: str, all_kinds: bool, secrets_too: bool = False) -> bool:
    """Whether this file is one of those that are listed. `all_kinds`: `list_all_text`. `secrets_too`: `hide_secret_files` is off."""
    name = os.path.basename(path)
    if is_known_kind(name):
        return True
    if not all_kinds or not secrets_too and name.lower().endswith(_HOLDS_KEYS):
        return False
    try:
        st = os.stat(path)
    except OSError:
        return False
    return stat.S_ISREG(st.st_mode) and _looks_like_text(path, st.st_mtime_ns, st.st_size)  # a pipe would never end
