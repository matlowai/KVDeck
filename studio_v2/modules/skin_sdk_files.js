/**
 * What an editor may do with files, as `sdk.files` of a trusted skin (see skin_sdk_shim.js).
 */
import { requestJson } from "./api_client.js";

export const files = {
  list: (prefix = "") => requestJson(`/api/studio/files?prefix=${encodeURIComponent(prefix)}`),
  lastStep: (path) => requestJson(`/api/studio/undo?path=${encodeURIComponent(path)}`).then((r) => r.step),
  takeBack: (eventId) => requestJson("/api/studio/undo", { method: "POST", body: { event_id: eventId } }),
  read: (path) => requestJson(`/api/studio/file?path=${encodeURIComponent(path)}`),
  write: (path, content, opts = {}) =>
    requestJson("/api/studio/file", {
      method: "PUT",
      body: {
        path,
        content,
        auto_mount_hot: opts.autoMountHot !== false,
        expected_revision: opts.expectedRevision ?? null,
        expected_hash: opts.expectedHash ?? null,
        preserve_slot: opts.preserveSlot !== undefined ? opts.preserveSlot : null,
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
