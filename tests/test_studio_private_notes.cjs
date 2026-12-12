const { chromium } = require("playwright-core"),
  assert = require("node:assert/strict");
(async () => {
  const fs = require("node:fs"),
    path = require("node:path");
  const dir = process.env.KVLINK_TEST_SCRATCH;
  if (!dir)
    throw Error(
      "Set KVLINK_TEST_SCRATCH to a project-local scratch directory.",
    );
  const context = await chromium.launchPersistentContext(
    fs.mkdtempSync(path.join(dir, "notes-")),
    {
      headless: false,
      channel: "chrome",
      chromiumSandbox: true,
      viewport: { width: 1300, height: 900 },
    },
  );
  try {
    const page = context.pages()[0];
    page.setDefaultTimeout(10000);
    const address = "http://127.0.0.1:8797",
      requests = [];
    await page.route("**/*", (r) => {
      requests.push([r.request().url(), r.request().postData()]);
      const routePath = new URL(r.request().url()).pathname;
      if (routePath === "/panel.js")
        return r.fulfill({
          path: path.resolve(
            __dirname,
            "../studio/skins/code_ide/coding_ab_panel.js",
          ),
          contentType: "text/javascript",
        });
      return r.fulfill({
        contentType: "text/html",
        body: `<div id="test"></div><script type="module">
 import {mountCodingABPanel} from '/panel.js';
 const rec={ok:true,tool_events:[{tool:'edit_file',ok:true,summary:'edited'},{tool:'read_file',ok:true}],final_text:'done'};
 const session={right_engine:'legacy_builtin',session_id:location.hash||'original',turns:[{turn_idx:1,timestamp:123,prompt:'fixture',left:rec,right:rec}]};
 const ab={status:async()=>({session}),run:async body=>fetch('/mock',{method:'POST',body:JSON.stringify({body,session})}),exportMarkdown:async()=>({markdown:JSON.stringify(session),filename:'test.md'})};
 await mountCodingABPanel({ab},document.querySelector('#test')).refresh();</script>`,
      });
    });
    await page.goto(address);
    const btn = (i) => page.locator("[data-private-key]").nth(i),
      dialog = page.locator(".cab-private-dialog"),
      input = dialog.locator("textarea");
    const open = async (i) => {
      await btn(i).click();
      await dialog.locator("textarea:enabled").waitFor();
      return input.inputValue();
    };
    const act = async (name) =>
      dialog.locator("[data-action=" + name + "]").click();
    const save = async (str) => {
      await input.fill(str);
      await act("save");
      await dialog.waitFor({ state: "hidden" });
    };
    async function run() {
      await page.locator("#cab-both-prompt").fill("synthetic");
      let req = page.waitForRequest("**/mock");
      await page.locator("#cab-btn-send-both").click();
      return (await req).postData();
    }
    const before = await run();
    assert.equal(await open(2), "");
    await save("response-only");
    assert.equal(await open(0), "");
    await save("PRIVATE-CANARY-17");
    await page.reload();
    assert.equal(await open(0), "PRIVATE-CANARY-17");
    await save("replacement-18");
    assert.equal(await open(1), "");
    await act("cancel");
    assert.equal(await open(3), "");
    await act("cancel");
    assert.equal(await open(2), "response-only");
    await act("delete");
    await act("delete");
    assert.equal(before, await run());
    const [file] = await Promise.all([
      page.waitForEvent("download"),
      page.locator("#cab-btn-export").click(),
    ]);
    const data = fs.readFileSync(await file.path(), "utf8");
    assert(
      !/PRIVATE-CANARY|replacement-18|response-only/.test(
        data + JSON.stringify(requests),
      ),
    );
    await page.goto(address + "/#sibling");
    await page.reload();
    assert.equal(await open(0), "");
    await act("cancel");
    await page.goto(address);
    await page.reload();
    assert.equal(await open(0), "replacement-18");
    assert.match(await dialog.locator("ol").textContent(), /PRIVATE-CANARY/);
    await act("delete");
    await act("delete");
    await page.reload();
    assert.equal(await open(0), "");
    assert.equal(await dialog.locator("ol").textContent(), "");
    console.log(
      "PASS save, reload, amend, event + lane separation, identical mock inputs, export, sibling, delete history",
    );
  } finally {
    await context.close();
  }
})();
