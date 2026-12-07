const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const path = require("node:path");

function extension(settings = {}, files = [], env = {}, activePath) {
  const clients = [];
  let listener;
  const vscode = {
    workspace: {
      workspaceFolders: [{ uri: { fsPath: "/project" } }, { uri: { fsPath: "/other" } }],
      getWorkspaceFolder: ({ fsPath }) => vscode.workspace.workspaceFolders.find(
        ({ uri }) => fsPath.startsWith(uri.fsPath + "/")
      ),
      getConfiguration: () => ({ get: (key, fallback) => settings[key] ?? fallback }),
      onDidChangeConfiguration: (handler) => { listener = handler; return { dispose() {} }; },
    },
    window: {
      activeTextEditor: activePath && { document: { languageId: "qvr", uri: { scheme: "file", fsPath: activePath } } },
      showErrorMessage: (text) => { throw new Error(text); },
    },
  };
  class LanguageClient {
    constructor(id, name, server, options) { Object.assign(this, {server, options, stops: 0}); clients.push(this); }
    async start() { this.started = true; }
    async stop() { this.stops++; }
  }
  const exports = {};
  vm.runInNewContext(fs.readFileSync(path.join(__dirname, "../out/extension.js"), "utf8"), {
    exports, process: { env, platform: "linux" }, require: (name) => ({
      fs: { existsSync: (name) => files.includes(name) }, path, vscode,
      os: { homedir: () => "/user" },
      "vscode-languageclient/node": { LanguageClient, TransportKind: { stdio: 0 } },
    })[name],
  });
  return { ...exports, clients, change: (key) => listener({ affectsConfiguration: (name) => name === key }) };
}

test("unset server setting discovers project and active environments", () => {
  assert.equal(extension({}, ["/project/.venv/bin/qvr-lsp"]).resolveServerCommand(), "/project/.venv/bin/qvr-lsp");
  assert.equal(extension({}, ["/active/Scripts/qvr-lsp.exe"], {VIRTUAL_ENV: "/active"}).resolveServerCommand(), "/active/Scripts/qvr-lsp.exe");
  assert.equal(extension().resolveServerCommand(), "qvr-lsp");
});
test("the active QVR worktree's venv takes precedence in a multi-root window", () => {
  const activePath = "/other/.worktrees/branch/docs/example.qvr";
  const servers = ["/project/.venv/bin/qvr-lsp", "/other/.worktrees/branch/.venv/bin/qvr-lsp"];
  assert.equal(extension({}, servers, {}, activePath).resolveServerCommand(), servers[1]);
  assert.equal(extension({"lsp.path": "${workspaceFolder}/local/qvr-lsp"}, servers, {}, activePath).resolveServerCommand(), "/other/local/qvr-lsp");
});
test("desktop launches discover installed user tools with a minimal PATH", () => {
  const installed = "/user/.local/bin/qvr-lsp";
  assert.equal(extension({}, [installed], {PATH: "/usr/bin:/bin"}).resolveServerCommand(), installed);
  assert.equal(extension({}, [installed, "/custom/bin/qvr-lsp"], {PATH: "/custom/bin"}).resolveServerCommand(), "/custom/bin/qvr-lsp");
});
test("explicit server commands and workspace paths are honored", () => {
  assert.equal(extension({"lsp.path": "custom-qvr"}).resolveServerCommand(), "custom-qvr");
  assert.equal(extension({"lsp.path": "${workspaceFolder}/env/qvr-lsp"}).resolveServerCommand(), "/project/env/qvr-lsp");
});
test("activation forwards target and supports untitled documents; settings restart the client", async () => {
  const settings = {"lsp.args": ["--stdio"], transpileTarget: "stan"};
  const ext = extension(settings);
  await ext.activate({ subscriptions: [] });
  assert.deepEqual(Array.from(ext.clients[0].server.args), ["--stdio", "--target", "stan"]);
  assert.equal(ext.clients[0].options.documentSelector[0].scheme, undefined);
  settings["lsp.enabled"] = false;
  ext.change("qvr.lsp.enabled");
  await new Promise(setImmediate);
  assert.equal(ext.clients[0].stops, 1);
  assert.equal(ext.clients.length, 1);
  settings["lsp.enabled"] = true;
  ext.change("qvr.lsp.enabled");
  await new Promise(setImmediate);
  assert.equal(ext.clients.length, 2);
});

test("deactivation cannot restart a client queued by settings", async () => {
  const ext = extension();
  await ext.activate({ subscriptions: [] });
  ext.change("qvr.lsp.path");
  await ext.deactivate();
  assert.equal(ext.clients.length, 1);
  assert.ok(ext.clients[0].stops >= 1);
});

test("the language client attaches to literate and Quarto files", async () => {
  const ext = extension();
  await ext.activate({ subscriptions: [] });
  const selectors = ext.clients[0].options.documentSelector;
  const publicationPatterns = Array.from(
    selectors.filter((selector) => selector.scheme === "file"),
    (selector) => selector.pattern
  );
  assert.deepEqual(publicationPatterns, ["**/*.qvr.md", "**/*.qmd"]);
});
