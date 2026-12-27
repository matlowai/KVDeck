/** What an agent in the browser asks of Studio. It is an agent there too: it goes with a pass of its own, never with the person's token. */
import { api } from "./api_client.js";

const MAY_USE = "kvdeck/may_use"; // `Pilots._may_use` in pilots.py

/** `givePass`: the page "/" keeps the person's token to itself, and fetches the pass on its own. */
export function createAgent(tab, givePass = (t) => api.agentPass(t)) {
  let agentPass = null;
  async function ask(method, params) {
    for (const again of [true, false]) {
      agentPass ||= givePass(tab);
      try {
        const said = await api.asAgent((await agentPass).pass, tab, { jsonrpc: "2.0", id: 1, method, params });
        if (said.error) throw new Error(said.error.message);
        return said.result;
      } catch (err) {
        if (err.status !== 403 || !again) throw err;
        agentPass = null; // it lasts an hour, and ends with Studio
      }
    }
  }
  const no = (text) => ({ content: [{ type: "text", text }], isError: true });
  return {
    ask,
    /** One of KVDeck's own tools. */
    call: (name, args) => ask("tools/call", { name, arguments: args }).catch((err) => no(`KVDeck did not answer: ${err.message}`)),
    /** A tool that a workspace has added. It works with the person's token, so before it runs Studio is asked with the agent's pass. `run` gets the agent's name. */
    async use(name, risk, args, run) {
      let may;
      try {
        may = await ask(MAY_USE, { name, risk, arguments: args });
      } catch (err) {
        return no(err.message);
      }
      return run(may.name);
    },
  };
}
