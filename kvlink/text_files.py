"""Which files of a project Studio lists, searches and loads: source code, documents and build files, by ending or name.

A list and not "whatever looks like text", for two reasons. Folders that a compiler fills hold thousands of small text files that
nobody wants to see. And a kind of file that nobody thought of stays out, so state files, key stores and password files (.tfvars,
.tfstate, .netrc, id_rsa, .conf, .ini, .properties) are not shown to a model by surprise. The rules of the guardrails come on top.
"""
from __future__ import annotations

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
