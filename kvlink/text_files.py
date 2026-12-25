"""Which files of a project Studio lists, searches and loads: source code, documents and build files, by ending or name.

A list and not "whatever looks like text", for two reasons. Folders that a compiler fills hold thousands of small text files that
nobody wants to see. And a kind of file that nobody thought of stays out, so state files, key stores and password files (.tfvars,
.tfstate, .netrc, id_rsa, .conf, .ini, .properties) are not shown to a model by surprise. The rules of the guardrails come on top.
"""
from __future__ import annotations

import re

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
