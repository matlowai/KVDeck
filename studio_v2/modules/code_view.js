/**
 * What stands around the editor in version 2: the tree of files and what it tells. The editor itself is the skin `code_ide` (skin_host.js).
 */
import { api } from "./api_client.js";
import { isPhone } from "./phone.js";
import { showToast } from "./utils.js";
import { createWorkspaceFilesDrawer } from "./workspace_files.js";

const FILES_CHANGED = /^(files_|undo:|pilot_wrote|agent_run_|coding_agent_turn_done|second_try|kept_by_undo)/;
const GIT = { M: "Changed since the last commit", A: "New since the last commit", D: "Deleted since the last commit", U: "New, Git does not know it yet" };

/** What Git says of each changed file, for the tree. */
export function gitSigns(summary) {
  return new Map((summary?.files || []).map((f) => {
    const sign = f.status === "??" ? "U" : /D/.test(f.status) ? "D" : /A/.test(f.status) ? "A" : "M";
    return [f.path, { sign, words: GIT[sign] }];
  }));
}

export function createCodeView({ sdk, emitLocal }) {
  let shown = false;
  let soon = 0;

  const files = createWorkspaceFilesDrawer({
    onOpenFile: (path, { stay } = {}) => emitLocal("open_file", { path, stay: stay || isPhone() }), // on a phone the keyboard waits for a tap in the text
    async onLoad(path, on) {
      try {
        if (on) await sdk.kv.mountFile(path, "T1");
        else await sdk.kv.evict(sdk.getState()?.activeBricks?.find((b) => b.file === path)?.id);
      } catch (err) {
        showToast(`${on ? "Not loaded" : "Not taken out"}: ${err.message}`, true);
      }
      await sdk.refreshState();
      files.render();
    },
  });
  sdk.ui.onLocal("unsaved_files", ({ paths }) => files.setUnsaved(paths));
  sdk.ui.onLocal("file_shown", ({ path }) => files.show(path));
  sdk.subscribe((st) => files.setLoaded(st?.activeBricks));
  for (const event of ["state_sync", "file_saved"]) {
    sdk.onEvent(event, (ev) => {
      if (!shown || (event === "state_sync" && !FILES_CHANGED.test(String(ev?.reason)))) return;
      clearTimeout(soon);
      soon = setTimeout(load, 400); // an agent writes several files in a row: once after them, not once for each
    });
  }

  async function load() {
    const git = api.getGitSummary().then(gitSigns, () => new Map());
    await files.load();
    files.setChanged(await git);
  }

  return {
    load,
    wire: files.wire,
    async sync(on) {
      shown = on;
      await files.sync(on);
      if (on) files.setChanged(await api.getGitSummary().then(gitSigns, () => new Map()));
    },
  };
}
