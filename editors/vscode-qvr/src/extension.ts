/**
 * VS Code extension entry point for QVR.
 *
 * Starts a `vscode-languageclient` against the `qvr-lsp` executable
 * shipped by the `quivers[lsp]` Python extra. The TM grammar continues
 * to handle initial highlighting; semantic tokens and diagnostics
 * arrive from the language server.
 */

import * as fs from "fs";
import * as os from "os";
import * as path from "path";
import * as vscode from "vscode";
import {
  LanguageClient,
  LanguageClientOptions,
  ServerOptions,
  TransportKind,
} from "vscode-languageclient/node";

let client: LanguageClient | undefined;
let pending: Promise<void> = Promise.resolve();
let deactivating = false;

/**
 * Locate the `qvr-lsp` executable.
 *
 * Resolution order:
 *  1. `qvr.lsp.path` setting (literal path; `${workspaceFolder}` is
 *     expanded). An explicit command is honored, including PATH commands.
 *  2. The nearest `.venv` above the active QVR document, within its workspace.
 *  3. Other workspace `.venv` directories, then `VIRTUAL_ENV`.
 *  4. `PATH`, then the user tool directory available to desktop launches.
 */
export function resolveServerCommand(): string {
  const document = vscode.window.activeTextEditor?.document;
  const uri = document?.uri.scheme === "file" && (
    document.languageId === "qvr" || /\.(?:qvr\.md|qmd)$/.test(document.uri.fsPath)
  ) ? document.uri : undefined;
  const folder = uri ? vscode.workspace.getWorkspaceFolder(uri) : undefined;
  const folders = vscode.workspace.workspaceFolders ?? [];
  const workspaceRoot = folder?.uri.fsPath ?? folders[0]?.uri.fsPath ?? "";
  const config = vscode.workspace.getConfiguration("qvr", uri);

  const configured = config.get<string>("lsp.path", "");
  if (configured) {
    const expanded = configured.replace(
      /\$\{workspaceFolder\}/g,
      workspaceRoot
    );
    return expanded;
  }

  const environments = new Set<string>();
  if (uri && folder) {
    let directory = path.dirname(uri.fsPath);
    const root = path.resolve(folder.uri.fsPath);
    let relative = path.relative(root, directory);
    while (relative && relative !== ".." && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative)) {
      environments.add(path.join(directory, ".venv"));
      directory = path.dirname(directory);
      relative = path.relative(root, directory);
    }
    environments.add(path.join(root, ".venv"));
  }
  for (const { uri: workspace } of folders) {
    environments.add(path.join(workspace.fsPath, ".venv"));
  }
  const virtualEnv = process.env.VIRTUAL_ENV;
  if (virtualEnv) {
    environments.add(virtualEnv);
  }
  const executable = process.platform === "win32" ? "qvr-lsp.exe" : "qvr-lsp";
  const pathDirectories = (process.env.PATH ?? "").split(path.delimiter).filter(Boolean);
  const userTools = process.env.UV_TOOL_BIN_DIR ?? path.join(os.homedir(), ".local", "bin");
  const candidates = [
    ...[...environments].flatMap((environment) => [
      path.join(environment, "bin", "qvr-lsp"),
      path.join(environment, "Scripts", "qvr-lsp.exe"),
    ]),
    ...pathDirectories.map((directory) => path.join(directory, executable)),
    path.join(userTools, executable),
  ];
  for (const candidate of candidates) {
    if (fs.existsSync(candidate)) {
      return candidate;
    }
  }
  return executable;
}

async function startClient(): Promise<void> {
  const config = vscode.workspace.getConfiguration("qvr");
  if (!config.get<boolean>("lsp.enabled", true)) {
    return;
  }
  const command = resolveServerCommand();
  const args = [...config.get<string[]>("lsp.args", [])];
  const target = config.get<string>("transpileTarget", "").trim();
  if (target) {
    args.push("--target", target);
  }

  const serverOptions: ServerOptions = {
    command,
    args,
    transport: TransportKind.stdio,
  };
  const clientOptions: LanguageClientOptions = {
    documentSelector: [
      { language: "qvr" },
      { scheme: "file", pattern: "**/*.qvr.md" },
      { scheme: "file", pattern: "**/*.qmd" },
    ],
    synchronize: {
      configurationSection: "qvr",
    },
  };

  client = new LanguageClient(
    "qvr",
    "QVR Language Server",
    serverOptions,
    clientOptions
  );
  await client.start();
}

export async function activate(context: vscode.ExtensionContext): Promise<void> {
  deactivating = false;
  const restart = (): Promise<void> => {
    pending = pending.then(async () => {
      await client?.stop();
      client = undefined;
      if (!deactivating) {
        await startClient();
      }
    }).catch((error: unknown) => {
      void vscode.window.showErrorMessage(`QVR language server: ${String(error)}`);
    });
    return pending;
  };
  context.subscriptions.push(vscode.workspace.onDidChangeConfiguration((event) => {
    if (["qvr.lsp.path", "qvr.lsp.args", "qvr.lsp.enabled"].some((key) => event.affectsConfiguration(key))) {
      void restart();
    }
  }));
  await restart();
}

export async function deactivate(): Promise<void> {
  deactivating = true;
  await pending;
  await client?.stop();
  client = undefined;
}
