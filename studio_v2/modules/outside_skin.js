/**
 * What a skin from the project folder may see and do. Both pages use this.
 *
 * Such a skin comes with the folder, so it is a foreign program: it gets the answers an agent gets, not those of the
 * person at the page. Names of files that are hidden from models do not reach it.
 */

export function outsideSkin(request, postState) {
  const asAgent = (path, body) => request(`${path}${path.includes("?") ? "&" : "?"}actor=agent`, body ? { method: "POST", body } : {});
  const readState = () => asAgent("/api/studio/state");
  let reading = false;
  let again = false;

  return {
    readState,

    /** The path if a model may see this file, else null. */
    visiblePath: (path) => path
      ? asAgent(`/api/studio/file?path=${encodeURIComponent(path)}`).then(() => path, () => null)
      : Promise.resolve(null),

    /** Something changed. Many changes in a row are read once more at the end, not once each. */
    async stateChanged() {
      again = true;
      if (reading) return;
      reading = true;
      try {
        while (again) {
          again = false;
          postState(await readState());
        }
      } catch {
        // the next change asks again
      } finally {
        reading = false;
      }
    },

    rpc: {
      "catalog.query": (params = {}) =>
        asAgent("/api/studio/catalog/query", {
          plan: params.plan ?? null,
          kql: params.kql ?? null,
          refresh: params.refresh !== false,
        }),
      "kv.mountFile": (params = {}) => {
        const path = String(params.path || "").trim();
        if (!path) throw new Error("kv.mountFile requires path");
        return asAgent("/api/studio/kv/mount", { path, tier: params.tier === "T2" ? "T2" : "T1" });
      },
      "kv.evict": async (params = {}) => {
        const id = String(params.brickId || params.brick_id || "").trim();
        if (!id) throw new Error("kv.evict requires brickId");
        const seen = (await readState()).activeBricks || [];
        if (!seen.some((b) => b.id === id)) throw new Error("That brick is not here");
        const res = await asAgent("/api/studio/kv/evict", { brick_id: id });
        return { ok: Boolean(res.ok) };
      },
    },
  };
}
