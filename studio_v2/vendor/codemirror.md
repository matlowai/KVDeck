# codemirror.js

The text editor of the code view: [CodeMirror 6](https://codemirror.net) (MIT, see `codemirror.LICENSE`) as one file. KVDeck serves it itself and
loads it only when the code view opens. Nothing is fetched from the net.

- Size: 1,044,190 bytes
- sha256: `9757930d9808f5e0903f23ffb7e99eca13139a38bc1a35015a3f365e71658bbf`

## Making it again

In an empty folder: `package.json` with the versions below, `entry.js` as below, then

    npm install --ignore-scripts --save-exact
    npx esbuild entry.js --bundle --minify --format=esm --target=firefox115,chrome110,safari16 --legal-comments=none --outfile=codemirror.js

| Package | Version | Checksum in the npm registry |
|---|---|---|
| @codemirror/autocomplete | 6.20.4 | `sha512-yF8RhOf2SXlg00+qtupzLhrglcas61boqaONiNcbPIebHCpJocpqTBA6dyrtUrQO47hqyTdeob/3XnYilT7TaQ==` |
| @codemirror/commands | 6.11.2 | `sha512-NbH6Q9lmcXvf9s5/mMJIwL2Hjl2NEdsN/dDlezGnaFOQgNZ59dT7ndKUf21/PIjJacD/Ti2Ifi4TsBkO6WHvsg==` |
| @codemirror/lang-cpp | 6.0.3 | `sha512-URM26M3vunFFn9/sm6rzqrBzDgfWuDixp85uTY49wKudToc2jTHUrKIGGKs+QWND+YLofNNZpxcNGRynFJfvgA==` |
| @codemirror/lang-css | 6.3.1 | `sha512-kr5fwBGiGtmz6l0LSJIbno9QrifNMUusivHbnA1H6Dmqy4HZFte3UAICix1VuKo0lMPKQr2rqB+0BkKi/S3Ejg==` |
| @codemirror/lang-go | 6.0.1 | `sha512-7fNvbyNylvqCphW9HD6WFnRpcDjr+KXX/FgqXy5H5ZS0eC5edDljukm/yNgYkwTsgp2busdod50AOTIy6Jikfg==` |
| @codemirror/lang-html | 6.4.12 | `sha512-pw2ReWKUqSkbvh76RAT4NYxiogRu+PWkR2ukAwO9uOgrm8uipkzjtKKtNpyeAQwHOqxEeSvAXZ6vr3AfyB9y/w==` |
| @codemirror/lang-java | 6.0.3 | `sha512-/+/Y132y1aq2p/u09Ddzq7E4DrJ3XKppEgqoltk5mYxq7YnVEkqDEAC/62tPoWSivoMiUkkbVi7RwdnwvCOwGg==` |
| @codemirror/lang-javascript | 6.2.5 | `sha512-zD4e5mS+50htS7F+TYjBPsiIFGanfVqg4HyUz6WNFikgOPf2BgKlx+TQedI1w6n/IqRBVBbBWmGFdLB/7uxO4A==` |
| @codemirror/lang-json | 6.0.2 | `sha512-x2OtO+AvwEHrEwR0FyyPtfDUiloG3rnVTSZV1W8UteaLL8/MajQd8DpvUb2YVzC+/T18aSDv0H9mu+xw0EStoQ==` |
| @codemirror/lang-markdown | 6.5.3 | `sha512-gNfFYi5jS6JkWD5kLW3cXB3g2uMYec9wzjYurMLDHeB0P2Ppc/Qe8UtDv7EBR5BzPQbkaW3/50+7qLtS//1Pqw==` |
| @codemirror/lang-python | 6.2.1 | `sha512-IRjC8RUBhn9mGR9ywecNhB51yePWCGgvHfY1lWN/Mrp3cKuHr0isDKia+9HnvhiWNnMpbGhWrkhuWOc09exRyw==` |
| @codemirror/lang-rust | 6.0.2 | `sha512-EZaGjCUegtiU7kSMvOfEZpaCReowEf3yNidYu7+vfuGTm9ow4mthAparY5hisJqOHmJowVH3Upu+eJlUji6qqA==` |
| @codemirror/lang-sass | 6.0.2 | `sha512-l/bdzIABvnTo1nzdY6U+kPAC51czYQcOErfzQ9zSm9D8GmNPD0WTW8st/CJwBTPLO8jlrbyvlSEcN20dc4iL0Q==` |
| @codemirror/lang-vue | 0.1.3 | `sha512-QSKdtYTDRhEHCfo5zOShzxCmqKJvgGrZwDQSdbvCRJ5pRLWBS7pD/8e/tH44aVQT6FKm0t6RVNoSUWHOI5vNug==` |
| @codemirror/lang-yaml | 6.1.4 | `sha512-JbApYqMivIa6ZwP8kCqqAU70QVehZqypbf8wpsdFh1GpPjEdJD54plnduHpd4SgsTdrWoTo2xJdCS1BpE6yBxw==` |
| @codemirror/language | 6.13.1 | `sha512-zfvU2r3TyylQLMj/te+5CnQ0rSqZi8B1oTCBbQkagcLW4Xc6imab6qN+pEJhsuNOLaJqiRyBXp9UhWA1DhVvDw==` |
| @codemirror/legacy-modes | 6.5.5 | `sha512-9ltT214oMb3Y1w5eAZMSigzrjzZnMI2Wa3Feq73rU/i4C56MkwrpfswfQYOr28C5pXr6dWwspNTMyeHXlzWMxg==` |
| @codemirror/merge | 6.13.0 | `sha512-JiGYUH7C3o+dDNdc3k8Rcn3aCkczWn3RgonF7n8Psy2S5YRlPFx60NRgcCoO69SVP9lxqDiedqHWt9dNP1dUWw==` |
| @codemirror/search | 6.7.3 | `sha512-pD3bONMUhzkg4+cTpk3mkh3UAveJbZ5fhqPlRhYsP7mgBPEGhyy+8aUvy7Nggsc8MlZMkS1SKGzC7iFGh4YkUw==` |
| @codemirror/state | 6.7.6 | `sha512-kAz+AncRtKuIknedxT1bq4XwXv4UowhbkHU1myPrtVb/jZtImWuV5BXzv5vK6i3kYACsdiZiQKFQQ5Mq7elW8w==` |
| @codemirror/streamparser | 6.0.0 | `sha512-JTFPF6xrfjt0mnfGPgzcLiMwYmvIyNaoizp8BYzv8FE8KrT6GBGDZ190rtt+O7Wke3gG/MFHyiY9YGNeimof4w==` |
| @codemirror/view | 6.44.5 | `sha512-mFVeR1A4126S6l/N6kaCLENrbXu3JhLRC1ClR62l1vG8YtS8ACL5YM3WGvIM7SBezmFcrNvBVB+rnThHNM5iJQ==` |
| @lezer/common | 1.5.7 | `sha512-3+3PN+M/3xSjrlQz8/wBPOl+JYGJ+G37ZszHfnhphFwj41qPUPxsz4WEic3ZyVpL23rX1qefaGqz0lA7jGUqwg==` |
| @lezer/cpp | 1.1.6 | `sha512-vh9gWWJOXFVY8HBHK3Twzq8MgwG2iN4GSyzBP9sCGTe37P15x2R14VaBQk0VA0ezTRN1KHYBBsHhvpGZ2Xy/pA==` |
| @lezer/css | 1.3.9 | `sha512-ZmzgvTOBdJWGIsY/ItAfN7UW8DV802oZG+jeG6E508SwEzz5YhuAajptpWPICvIyqYAD2+VjMdOS40GgGkyEOQ==` |
| @lezer/go | 1.0.3 | `sha512-7AyEJnfruE+WE1oqnU7EmQai9i1IjcdjfZpC3dX3pjJ1N5oLG6kqp7wk2phsdt3TRFmLPl97mdYXq+DGYl2IVg==` |
| @lezer/highlight | 1.2.5 | `sha512-O1GMVKgtf5YspFaRzpmqkVgMtIk2HG9uMAbH6wdAIdNh3TVzCsch/+cRi+6l2//UGDKe6NB9BW3cvuR5ezMQ0w==` |
| @lezer/html | 1.3.14 | `sha512-eX9cwtLgt4q+C+M0ILnAf83PWkoF4OWijkk7sJmmnHhG/hZNKi4CHS1Fsk2xrvL3LkpaBokNuK7awwyL/Hc6kA==` |
| @lezer/java | 1.2.4 | `sha512-fzq1gtpgUQG6s+VxTUexrGPyJqCC2zFF348P6NsvUH2p16IB7VpZAll4zRoYzjQR1Paf+HZQwYxYcs71Pdj3bg==` |
| @lezer/javascript | 1.5.8 | `sha512-iUlrcmNPQNI4oK+a4dQsuswiLrXcUqXH2lWuVSxaRsLyWkQC/sla2qKwQQeiEL/lMDTwGNinQUQwRCvEjkiO8A==` |
| @lezer/json | 1.0.3 | `sha512-BP9KzdF9Y35PDpv04r0VeSTKDeox5vVr3efE7eBbx3r4s3oNLfunchejZhjArmeieBH+nVOpgIiBJpEAv8ilqQ==` |
| @lezer/lr | 1.4.14 | `sha512-f1RBJ41YrcpBXZZyQ29T47mF0QiMlkyPzmAfjejqBIl4pbtsF2lXMVcxI6KR4JjDvT4Jn3Jl2KlQECP74L8r3Q==` |
| @lezer/markdown | 1.8.3 | `sha512-rI5BN6IpWmigtUPwvWvFck8/nptMhyYshEKCnyponMu8B+lBlt1d9rMbwHm4ejS+wd1fwd6P7hgAWZirfZ1lYg==` |
| @lezer/python | 1.1.22 | `sha512-GWrnkZE2KAHPIcuMXiWlYsqR8yMj/1Nb2zQCeA4KpdmQWoJLPnXAVHRL2sZlJVCsgEfgAuyQF/n2hVmPyn7zEw==` |
| @lezer/rust | 1.0.3 | `sha512-XxErOjZzQ7yJt1agUT4fu9qQvESZ3acgoxpPaPTPOiUx+duCjaVAtZGFIgphkHxlN05djdVAIOy/wItShMEjqQ==` |
| @lezer/sass | 1.1.0 | `sha512-3mMGdCTUZ/84ArHOuXWQr37pnf7f+Nw9ycPUeKX+wu19b7pSMcZGLbaXwvD2APMBDOGxPmpK/O6S1v1EvLoqgQ==` |
| @lezer/yaml | 1.1.0 | `sha512-BQYEPmT/2aOJM5mJ0dwDmGp33CyQb9XBAEh389zSnsvO/4WgPx1HGNqz5ZwP8hYkZaDNf757XyHIjAf2gUu49w==` |
| @marijn/find-cluster-break | 1.0.4 | `sha512-Wy0V7+SGUjnF9/TkiM1hKVDPj7jKXduPNboMVtHTA8dySMURWqfg/JZ9E2Sq8JgSJmkl7k7Qe9FLeMSrSraWmQ==` |
| crelt | 1.0.7 | `sha512-aK6BbWfhf4U/wCcLHKPJl/xa6VkVstRaPywWtMKGwuOLc/wZTyQYuoxgvZnNsBvv7Kg3YTBQYYBCggcviQczuA==` |
| style-mod | 4.1.5 | `sha512-WQ2llCZa9sZSkJA+aOwpg5DkfbAXFKGh//t3MRTBeruFiSBC+GXUmbBzrw3bXyboCWAbtCW9InDfBsXrRD/rAg==` |
| w3c-keyname | 2.2.8 | `sha512-dpojBhNsCNN7T82Tm7k26A6G9ML3NkhDsnw9n/eoxSRlVBB4CEtIQ/KTCLI2Fwf3ataSXRhYFkQi3SlnFwPvPQ==` |
| esbuild | 0.28.2 | `sha512-HKVLS8dvII+xoKW9kmqxbRKrnWEXfJJr/FZhhJmiqIB0e053QNYFqOBouTMO/k5sID4MvCiUCvv8b9M4h32wIA==` |
| @esbuild/linux-x64 | 0.28.2 | `sha512-4xTZr1FUmSoQW4XIWmit3tzQrUTZM+N3P0XV8xROKYF50XfI7xeO90+1bZvNwxIufQ9hDQVRJH5YhgPVF8A/HQ==` |

`entry.js`:

```js
// What KVDeck takes from CodeMirror 6. Everything else is left out by the bundler.
export { Compartment, EditorSelection, EditorState, Prec, RangeSet, StateEffect, StateField, Transaction, ChangeSet, Text } from "@codemirror/state";
export {
  Decoration, EditorView, GutterMarker, crosshairCursor, drawSelection, dropCursor, gutter, highlightActiveLine, highlightActiveLineGutter,
  highlightSpecialChars, keymap, lineNumbers, placeholder, rectangularSelection,
} from "@codemirror/view";
export { copyLineDown, copyLineUp, defaultKeymap, indentLess, indentMore, indentWithTab, insertBlankLine, addCursorAbove, addCursorBelow, selectLine, moveLineDown, moveLineUp, standardKeymap, toggleComment, toggleBlockComment, deleteLine } from "@codemirror/commands";
export { HighlightStyle, LanguageDescription, LanguageSupport, StreamLanguage, bracketMatching, codeFolding, defaultHighlightStyle, foldGutter, foldKeymap, indentOnInput, indentUnit, syntaxHighlighting, syntaxTree } from "@codemirror/language";
export { closeSearchPanel, getSearchQuery, gotoLine, highlightSelectionMatches, openSearchPanel, search, selectMatches, findNext, findPrevious, searchKeymap, searchPanelOpen, selectNextOccurrence, SearchQuery, setSearchQuery } from "@codemirror/search";
export { autocompletion, closeBrackets, closeBracketsKeymap, completeAnyWord, completionKeymap } from "@codemirror/autocomplete";
export { MergeView, unifiedMergeView, getChunks, goToNextChunk, goToPreviousChunk } from "@codemirror/merge";
export { tags } from "@lezer/highlight";

import { LanguageDescription, LanguageSupport, StreamLanguage } from "@codemirror/language";
import { javascript } from "@codemirror/lang-javascript";
import { html } from "@codemirror/lang-html";
import { css } from "@codemirror/lang-css";
import { json } from "@codemirror/lang-json";
import { python } from "@codemirror/lang-python";
import { rust } from "@codemirror/lang-rust";
import { cpp } from "@codemirror/lang-cpp";
import { go } from "@codemirror/lang-go";
import { java } from "@codemirror/lang-java";
import { markdown, markdownLanguage } from "@codemirror/lang-markdown";
import { yaml } from "@codemirror/lang-yaml";
import { vue } from "@codemirror/lang-vue";
import { sass } from "@codemirror/lang-sass";
import { toml } from "@codemirror/legacy-modes/mode/toml";
import { shell } from "@codemirror/legacy-modes/mode/shell";
import { csharp, dart, kotlin, scala, shader } from "@codemirror/legacy-modes/mode/clike";
import { lua } from "@codemirror/legacy-modes/mode/lua";
import { ruby } from "@codemirror/legacy-modes/mode/ruby";
import { swift } from "@codemirror/legacy-modes/mode/swift";
import { dockerFile } from "@codemirror/legacy-modes/mode/dockerfile";
import { cmake } from "@codemirror/legacy-modes/mode/cmake";
import { properties } from "@codemirror/legacy-modes/mode/properties";
import { diff } from "@codemirror/legacy-modes/mode/diff";

const old = (mode) => new LanguageSupport(StreamLanguage.define(mode));

/** The languages, by name and file ending. Each is made ready when a file asks for it. */
export const languages = [
  ["JavaScript", "js mjs cjs", () => javascript({ jsx: true }), ["js"]],
  ["JSX", "jsx", () => javascript({ jsx: true })],
  ["TypeScript", "ts mts cts", () => javascript({ typescript: true }), ["ts"]],
  ["TSX", "tsx", () => javascript({ typescript: true, jsx: true })],
  ["Vue", "vue", () => vue()],
  ["HTML", "html htm svelte astro svg xml", () => html()],
  ["CSS", "css less", () => css()],
  ["SCSS", "scss", () => sass()],
  ["Sass", "sass", () => sass({ indented: true })],
  ["JSON", "json jsonc webmanifest", () => json()],
  ["Python", "py pyi pyx pxd gd", () => python(), ["py"]],
  ["Rust", "rs", () => rust(), ["rs"]],
  ["C++", "cpp cc cxx hpp hh hxx inl ipp tpp cu cuh mm ino", () => cpp()],
  ["C", "c h m", () => cpp()],
  ["Go", "go", () => go()],
  ["Java", "java groovy gradle", () => java()],
  ["Markdown", "md markdown mdx", () => markdown({ base: markdownLanguage, codeLanguages: languages })],
  ["YAML", "yaml yml", () => yaml(), ["yml"]],
  ["TOML", "toml", () => old(toml)],
  ["Shell", "sh bash zsh fish", () => old(shell), ["sh", "bash", "console"]],
  ["C#", "cs", () => old(csharp), ["csharp", "cs"]],
  ["Kotlin", "kt kts", () => old(kotlin)],
  ["Scala", "scala", () => old(scala)],
  ["Dart", "dart", () => old(dart)],
  ["Shader", "glsl vert frag comp hlsl wgsl metal cl", () => old(shader), ["glsl"]],
  ["Lua", "lua", () => old(lua)],
  ["Ruby", "rb", () => old(ruby)],
  ["Swift", "swift", () => old(swift)],
  ["Dockerfile", "", () => old(dockerFile), [], /^(Dockerfile|Containerfile)/],
  ["CMake", "cmake", () => old(cmake), [], /^CMakeLists\.txt$/],
  ["INI", "ini cfg conf properties env editorconfig", () => old(properties), [], /^\.env/],
  ["Diff", "diff patch", () => old(diff)],
].map(([name, ends, load, alias = [], filename]) => LanguageDescription.of({ name, alias, extensions: ends.split(" ").filter(Boolean), filename, load: async () => load() }));
```
