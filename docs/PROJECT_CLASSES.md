# Project classes: links and checks for your kind of project

**New (December 23, 2026).** So far this was tried on small made-up projects only: a story, a research folder and a code project. The list of findings was tested against a real server, but nobody has looked at it in a browser yet. Expect rough edges, and please tell us about them.

KVDeck Studio keeps a graph of your files: which code imports which, which scene a person appears in. It uses these links to find what belongs together. A project class tells Studio about the links that matter in *your* project, and lets it look for things that do not fit.

You write one file, `.kvstudio/class.json`, in your project folder. Without it, everything works as before.

The file is data only. It cannot run anything, and it cannot show a model what you have hidden: that is still up to your Guardrails. Agents can neither read nor write it.

## Example: a story

A scene has a few lines at its top, for example:

```
---
chapter: 4
pov: Ada Lee
characters: [Ada Lee, Bo]
pays: [the letter]
---
```

This class file turns them into links and checks them:

```json
{
  "links": [
    {"field": "pov", "kind": "appears_in", "folders": ["characters"], "from": "target"},
    {"field": "characters", "kind": "appears_in", "folders": ["characters"], "from": "target"},
    {"field": "pays", "kind": "pays", "folders": ["promises"]}
  ],
  "order": "chapter",
  "checks": [
    {"name": "Unknown character", "form": "unknown", "field": "characters",
     "say": "{name} is in this scene, but has no character sheet. A typo, or somebody new?"},
    {"name": "Whose eyes?", "form": "missing", "field": "pov", "in": ["scenes"],
     "say": "This scene does not say through whose eyes we see it."},
    {"name": "Promise not kept", "form": "alone", "kind": "pays", "in": ["promises"],
     "say": "No scene keeps this promise yet."},
    {"name": "Too early", "form": "early", "kind": "pays",
     "say": "This scene pays off {file}, but comes before it was set up."}
  ]
}
```

## Example: research

A claim names the runs it rests on: `evidence: [runs/a.md, runs/b.md]`.

```json
{
  "links": [{"field": "evidence", "kind": "rests_on"}],
  "checks": [
    {"name": "No evidence", "form": "alone", "kind": "rests_on", "in": ["claims"]},
    {"name": "Evidence is gone", "form": "unknown", "field": "evidence"}
  ]
}
```

## Links

| Entry | Meaning |
|---|---|
| `field` | The line at the top of a Markdown or text file |
| `kind` | Your name for the link, in small letters |
| `folders` | Look for the name among the files in these folders: "Ada Lee" finds `characters/ada_lee.md`. Leave it out if the field holds paths |
| `from` | `"target"` turns the link round, so that it goes from the named file to this one |

If a name could mean two files, no link is made. If you write `links`, they replace the ones Studio makes from `pov`, `characters`, `location` and `depends_on`, so list those that you want to keep. Imports in code are always linked.

## The four checks

| `form` | Finds | Needs |
|---|---|---|
| `unknown` | A name that fits no file, or more than one | `field`, one that makes links |
| `missing` | A file without this field | `field`, `in` |
| `alone` | A file that has no link of this kind. With `other`, no link with a file in those folders | `kind`, `in` |
| `early` | A file that stands before one that it needs | `kind`, and `order` at the top level: the field with the number |

Add `say` to tell the finding in your own words: `{"name": "Never paid", "form": "alone", "kind": "pays", "in": ["promises"], "say": "No scene keeps this promise yet."}`. In it `{name}` stands for the name that was not found (`unknown`), and `{file}` for the file that is needed (`early`).

For code, `alone` finds source files that no test imports: `{"name": "No test", "form": "alone", "kind": "imports", "in": ["src"], "other": ["tests"]}`.

## Running them

Open Chronicler in Studio and go to its table. If your class file has checks, there is a button **Checks**. They run only when you press it. Each finding has three answers:

- **Real:** an open note at the file, for you to repair.
- **On purpose** and **False alarm:** a note that is already resolved.

An answered finding stays away as long as the same words stand there. Delete the note and it comes back.

If the class file has a mistake, the list says which one, and your links stay as they were.
