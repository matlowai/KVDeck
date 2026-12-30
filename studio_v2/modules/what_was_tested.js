/**
 * Under an answer of the coding agent: which tests ran after its last change of a file, and how they ended. Counted from the commands that
 * ran, never from the words of the model: it often runs the tests that it thinks of and calls them the test suite.
 */
const RUNNER = /(?:^|[;&|(\n])[ \t]*(?:\w+=\S*\s+)*(?:(?:timeout \S+|time|env|nice|npx|bunx|uv run|poetry run|pipenv run|hatch run|xvfb-run|\w+=\S*)\s+)*(?:\S*python[\d.]*\s+(?:-[A-Za-z]\s+)*-m\s+|[^\s;&|()]*\/)?(pytest|py\.test|unittest|tox|nox|cargo (?:test|nextest)|go test|(?:npm|pnpm|yarn|bun) (?:run )?(?:-s |--silent )?test[\w:-]*|npm t|vitest|jest|mocha|node --test|deno test|make (?:test|check)|ctest|rspec|phpunit|mvn test|gradlew? test|dotnet test)(?=[\s;&|)]|$)([^|;&\n<>)]*)/g;
const IS_TEST = /(^|\/)(tests?|__tests__|specs?)\/|(^|\/)test_[^/]*$|[._-](test|spec)\.[^/]*$/i;
const PICKS = /(^|\s)(-k|-m|-g|-t|--grep|--lf|--ff|--sw|-run|--test-only|--last-failed|--ignore|--ignore-glob|--deselect|--exclude|--skip)(\s|=|$)/; // options that choose some tests
const ALL_OF_THEM = /^(run|\.|\.\/?|\.\.\.|\.\/\.\.\.|discover|(\S*\/)?(tests?|__tests__|specs?)\/?)$/i; // the folder with the tests, or everything; `vitest run`

/** The tests that a command ran: [{words, some, piped}]. `some`: it names files or picks. Text for a program (`<<'EOF'`) is not looked at. */
export function testsIn(command) {
  const text = String(command || "").replace(/<<-?\s*(['"]?)(\w+)\1([^\n]*)\n[\s\S]*?\n\2(?=\n|$)/g, "$3");
  return [...text.matchAll(RUNNER)].filter((m) => !/(^|\s)(--version|--help|-h|--collect-only|--co|--fixtures)(\s|$)/.test(m[2])).map((m) => {
    const after = text.slice(m.index + m[0].length);
    const rest = (/^>/.test(after) ? m[2].replace(/\s\d$/, "") : m[2]).trim(); // the 2 of `2>&1`
    const named = rest.split(/\s+/).filter((w, i, all) => w && !w.startsWith("-") && !/^-[ncps]$/.test(all[i - 1] || ""));
    return { words: `${m[1]} ${rest}`.trim(), some: PICKS.test(rest) || named.some((w) => !ALL_OF_THEM.test(w)), piped: /^(\d?>>?\s*(&\d|[^\s|]+)\s*)*\|(?!\|)/.test(after) };
  });
}

/** The lines in which test programs sum up. Any other number (a linter's "9 errors") says nothing about tests. */
const SUMS = [
  /^=*[ \t]*((?:\d+ (?:subtests? )?(?:failed|passed|errors?|skipped|deselected|xfailed|xpassed|warnings?|rerun)(?:, )?)+) in [\d.]+s/gm, // pytest
  /^(?:ℹ|#) ((?:pass|fail) \d+)/gm, // node
  /^[ \t]*Tests:?[ \t]+(.*\d+ (?:passed|failed).*)$/gm, // jest, vitest
  /^[ \t]+(\d+ (?:passing|failing))\b/gm, // mocha
  /^test result: \w+\. (\d+ passed; \d+ failed)/gm, // cargo
  /^FAILED \(((?:(?:failures|errors)=\d+(?:, )?)+)/gm, // unittest
];

/** {failed, passed} as the test programs have written them, or null. */
function countsIn(printed) {
  const lines = SUMS.flatMap((re) => [...printed.matchAll(re)].map((m) => m[1]));
  const n = (re) => lines.reduce((sum, line) => sum + [...line.matchAll(re)].reduce((s, m) => s + Number(m[1] ?? m[2]), 0), 0);
  const failed = n(/(\d+) (?:subtests? )?(?:failed|errors?|failing)\b|\b(?:fail |failures=|errors=)(\d+)/g);
  const passed = n(/(\d+) (?:passed|passing)\b|\bpass (\d+)/g);
  return lines.length || /^OK\b/m.test(printed) ? { failed, passed } : null;
}

/** One line, or "" if there is nothing true to say. */
export function testedLine(receipt) {
  if (!receipt?.coding_agent) return "";
  const events = receipt.tool_events || [];
  const seen = new Set(events.flatMap((e) => (["edit_file", "write_file", "read_file"].includes(e.tool) ? [e.path, e.arguments?.path, ...(e.mutated_paths || [])] : [])));
  const writes = (e) => ["edit_file", "write_file", "undo_last_answer"].includes(e.tool) && e.mutated_paths?.length;
  if (!events.some(writes)) return "";
  // also a command that writes such a file, a formatter for example; what a build or a test tool makes is no change
  const edits = events.map((e, i) => (writes(e) || (e.tool === "run_command" && e.mutated_paths?.some((p) => seen.has(p))) ? i : -1)).filter((i) => i >= 0);
  const runs = events.flatMap((e, i) => (e.tool === "run_command" && !e.denied && /\nexit=/.test(e.raw_text || "") ? testsIn(e.arguments?.command).map((t) => ({ ...t, i, e })) : []));
  const after = runs.filter((r) => r.i > edits.at(-1));
  if (!after.length) {
    const hasTests = runs.length || events.some((e) => [e.arguments?.path, ...(e.mutated_paths || [])].some((p) => p && IS_TEST.test(p)));
    return hasTests ? "KVDeck saw no tests run after the last change of a file." : "";
  }
  const codeOf = (e) => Number(/\nexit=(-?\d+)/.exec(e.raw_text)?.[1]);
  const known = (r) => !r.piped || typeof r.e.tests_passed === "boolean"; // KVDeck knows how the tests themselves ended, not only what `tail` gave
  const cut = (e) => codeOf(e) < 0 || /\nexit=[^\n]* \[(?:TIMEOUT|Ended by KVDeck)/.test(e.raw_text) || Boolean((receipt.aborted || receipt.stopped || receipt.timed_out) && e === events.at(-1) && codeOf(e));
  const counted = after.map((r) => ({ ...r, counts: countsIn(r.e.raw_text), cut: cut(r.e) }));
  const whole = counted.filter((r) => !r.cut);
  // where nothing at all has changed since, a test that failed counts more than others that passed later; and a run of all more than one of a few
  const last = counted.findLast((r) => r.counts?.failed && !events.slice(r.i + 1).some((e) => e.mutated_paths?.length)) || whole.findLast((r) => !r.some) || whole.at(-1) || counted.at(-1);
  const { counts } = last;
  const code = codeOf(last.e);
  const all = after.filter((r) => r.i === last.i).map((r) => r.words).join(" and ");
  const words = all.length > 100 ? `${all.slice(0, 97)}...` : all;
  if (counts?.failed) return `Not all tests passed after the last change, ${counts.failed} failed: ${words}`;
  if (last.cut) return `The tests after the last change were stopped before their end: ${words}`;
  if (last.e.tests_passed === false || (code && known(last) && !last.e.tests_passed)) return `The tests after the last change ended with an error (exit code ${code}): ${words}`;
  if (!counts && !known(last)) return `Tests ran after the last change, and KVDeck cannot see how they ended: ${words}`;
  const how = (r) => `${r.words.length > 100 ? `${r.words.slice(0, 97)}...` : r.words}, ${r.counts?.passed ? `${r.counts.passed} passed` : "without an error"}`;
  if (!last.some) return `Tests after the last change: ${how(last)}.`;
  const each = new Map(whole.filter((r) => (r.e.tests_passed ?? !codeOf(r.e)) && (r.counts || known(r))).map((r) => [r.words, how(r)]));
  each.delete(last.words); // the last one stands first
  const others = [...each.values()].reverse();
  return `Tests after the last change: ${[how(last), ...others.slice(0, 2)].join("; ")}${others.length > 2 ? `; and ${others.length - 2} more` : ""}. KVDeck saw no run of all tests.`;
}
