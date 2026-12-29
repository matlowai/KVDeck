/**
 * What an editor may do with files, as `sdk.files` of a trusted skin (see skin_sdk_shim.js).
 */
import { requestJson } from "./api_client.js";

export const files = {
  list: (prefix = "") => requestJson(`/api/studio/files?prefix=${encodeURIComponent(prefix)}`),
  lastStep: (path) => requestJson(`/api/studio/undo?path=${encodeURIComponent(path)}`).then((r) => r.step),
  takeBack: (eventId) => requestJson("/api/studio/undo", { method: "POST", body: { event_id: eventId } }),
  /** An editor has one sign for the end of a line, whatever the file has. Saving puts the file's own back. */
  read: (path) => requestJson(`/api/studio/file?path=${encodeURIComponent(path)}&own=1`)
    .then((r) => (typeof r?.content === "string" ? { ...r, content: r.content.replace(/\r\n?/g, "\n") } : r)),
  write: (path, content, opts = {}) =>
    requestJson("/api/studio/file", {
      method: "PUT",
      body: {
        path,
        content,
        own: true, // the person opens and saves files with passwords too; models still do not get them
        auto_mount_hot: opts.autoMountHot !== false,
        expected_revision: opts.expectedRevision ?? null,
        expected_hash: opts.expectedHash ?? null,
        preserve_slot: opts.preserveSlot !== undefined ? opts.preserveSlot : null,
        store_later: Boolean(opts.storeLater), // do not wait until the model server has the text too
      },
    }),
  commit: (edits, opts = {}) =>
    requestJson("/api/studio/files/commit", {
      method: "POST",
      body: { edits, auto_mount_hot: Boolean(opts.autoMountHot) },
    }),
  split: ({ path, splitOffset, newPath = null, newTitle = null, expectedHash = null } = {}) =>
    requestJson("/api/studio/files/split", {
      method: "POST",
      body: {
        path,
        split_offset: splitOffset,
        new_path: newPath,
        new_title: newTitle,
        expected_hash: expectedHash,
      },
    }),
};
