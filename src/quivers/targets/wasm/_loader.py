"""Generate a browser binding and type declarations from one frame schema."""

from __future__ import annotations

import json

# Keep the manifest private. In particular user code cannot substitute an
# input offset or another digest after the module has been verified.
_LOADER = r"""
const arrays = {real: Float64Array, integer: BigInt64Array, truth: Uint8Array};
const own = (v, key) => v != null && Object.hasOwn(v, key);

function scalar(kind, v) {
  if (kind === "integer" && typeof v === "bigint" && BigInt.asIntN(64, v) === v) return v;
  if (kind === "real" && typeof v === "number") return v;
  if (kind === "truth" && typeof v === "boolean") return Number(v);
  throw new TypeError("Invalid " + kind + " scalar");
}

function setInput(buffer, leaf, args) {
  let v = args;
  for (const field of leaf.path) {
    if (!own(v, field)) throw new TypeError("Missing input " + leaf.path.join("."));
    v = v[field];
  }
  if (leaf.kind === "string") {
    if (typeof v !== "string") throw new TypeError("Expected a string");
    const bytes = new TextEncoder().encode(v);
    if (bytes.length > leaf.size-4) throw new RangeError("String exceeds string_bytes");
    if (new TextDecoder("utf-8",{fatal:true,ignoreBOM:true}).decode(bytes) !== v)
      throw new TypeError("Unpaired surrogate");
    new DataView(buffer).setUint32(leaf.offset,bytes.length,true);
    const slot = new Uint8Array(buffer,leaf.offset+4,leaf.size-4);
    slot.fill(0);
    slot.set(bytes);
    return;
  }
  const A = arrays[leaf.kind];
  const target = new A(buffer, leaf.offset, leaf.size / A.BYTES_PER_ELEMENT);
  if (!leaf.shape.length) {
    target[0] = scalar(leaf.kind, v);
    return;
  }
  const {data, shape} = v;
  if (!(data instanceof A) || data.length !== target.length || !Array.isArray(shape) ||
      shape.length !== leaf.shape.length || leaf.shape.some((d,i) => d !== shape[i])) {
    throw new TypeError("Invalid shape or type for " + leaf.path.join("."));
  }
  target.set(data);
}

function read(buffer, entry) {
  const result = Object.create(null);
  for (const leaf of entry.outputs.leaves) {
    const offset = entry.inputs.size + leaf.offset;
    let value;
    if (leaf.kind === "string") {
      const count = leaf.shape[0] ?? 1;
      const stride = leaf.size/count;
      const view = new DataView(buffer);
      const decoder = new TextDecoder("utf-8",{fatal:true,ignoreBOM:true});
      function decode(i) {
        const pos = offset+i*stride;
        const n = view.getUint32(pos,true);
        if (n > stride-4) throw new RangeError("Invalid string length");
        return decoder.decode(new Uint8Array(buffer,pos+4,n));
      }
      value = leaf.shape.length ? {shape:leaf.shape.slice(),data:Array.from({length:count},(_,i)=>decode(i))} : decode(0);
    } else {
      const A = arrays[leaf.kind];
      const raw = new A(buffer,offset,leaf.size / A.BYTES_PER_ELEMENT);
      value = leaf.shape.length ? {shape: leaf.shape.slice(), data: raw.slice()}
        : leaf.kind === "truth" ? Boolean(raw[0]) : raw[0];
    }
    if (!leaf.path.length) return value;
    let parent = result;
    for (const field of leaf.path.slice(0, -1)) parent = parent[field] ??= Object.create(null);
    parent[leaf.path.at(-1)] = value;
  }
  return result;
}

export async function instantiate(bytes) {
  const copy = new Uint8Array(bytes).slice();
  const digest = new Uint8Array(await crypto.subtle.digest("SHA-256", copy));
  if (Array.from(digest, n => n.toString(16).padStart(2,"0")).join("") !== abi.sha256)
    throw new Error("Wasm module and QVR interface disagree");
  const module = await WebAssembly.compile(copy);
  const imports = WebAssembly.Module.imports(module);
  if (imports.length !== abi.imports.length || imports.some((x,i) =>
      x.module !== "math" || x.kind !== "function" || x.name !== abi.imports[i]))
    throw new Error("Unexpected Wasm imports");
  const math = Object.fromEntries(abi.imports.map(k => [k, Math[k]]));
  return {
    traceEvent(name, trace, index) {
      if (!own(abi.exports, name) || !["trace","replay"].includes(abi.exports[name].mode))
        throw new RangeError("Expected a trace export");
      if (!Number.isSafeInteger(index) || index < 0 || index >= trace.count)
        throw new RangeError("Event outside trace");
      const site = abi.exports[name].events[Number(trace.sites.data[index]) - 1];
      if (!site) throw new RangeError("Unknown trace site");
      const path = [], rows = trace.paths.data;
      let shot = Number(trace.shots.data[index]);
      while (shot !== 0) {
        if (!Number.isSafeInteger(shot) || shot < 1 || 2 * shot > rows.length)
          throw new RangeError("Invalid resumption index");
        const parent = Number(rows[2 * shot - 2]);
        if (parent >= shot) throw new RangeError("Cyclic resumption path");
        path.push(Number(rows[2 * shot - 1]));
        shot = parent;
      }
      const ends = trace.address_ends.data, frames = trace.addresses.data;
      const start = index ? Number(ends[index - 1]) : 0, end = Number(ends[index]);
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) ||
          start < 0 || start > end || 2 * end > frames.length)
        throw new RangeError("Invalid dynamic address bounds");
      const dynamicPath = [], clauses = [];
      let parts = null;
      for (let i = end - 1; i >= start; i--) {
        const id = Number(frames[2*i]), serial = Number(frames[2*i+1]);
        if (!Number.isSafeInteger(serial) || serial < 0)
          throw new RangeError("Invalid address index");
        if (id === -3 || id === -2) {
          const siteKey = abi.exports[name].instructions[serial];
          if (typeof siteKey !== "string" || ((id === -3) !== (parts === null)))
            throw new RangeError("Invalid clause site");
          (parts ??= []).push(siteKey);
          continue;
        }
        if (parts && id === 0) {
          clauses.push({scope:"handler-clause", key:parts.join("/")});
          parts = null;
          continue;
        }
        if (parts && id === -1) {
          parts.push("runtime-call:" + serial);
          continue;
        }
        const returning = id < -7, named = returning || id > 0;
        const callee = abi.exports[name].instructions[returning ? -7-id : id];
        const scope = returning ? "handler-return" : id > 0 ? "call" : ["instance","loop","traverse"][-4-id];
        if (!scope || (named && typeof callee !== "string"))
          throw new RangeError("Invalid dynamic address component");
        const key = named ? callee + "#" + serial : serial;
        if (parts) parts.push(scope + ":" + key);
        else dynamicPath.push({scope, key});
      }
      if (parts) throw new RangeError("Unterminated clause address");
      return {
        dynamicPath: site.prefix.concat(dynamicPath,clauses,site.suffix), label: site.label, kind: site.kind, value: trace.events.data[index],
        module: site.module, line: site.line, staticSite: site.provenance.static_site,
        resumptionPath: path.reverse().concat(site.provenance.resumption_path)
      };
    },
    bind(name, fixed = {}) {
      if (!own(abi.exports, name)) throw new RangeError("Unknown QVR export");
      const entry = abi.exports[name];
      const wasm = new WebAssembly.Instance(module, {math}).exports;
      const fields = new Set(entry.inputs.leaves.map(l => l.path[0]));
      const resident = new Set(Object.keys(fixed));
      for (const k of resident) if (!fields.has(k)) throw new TypeError("Unknown input " + k);
      const pending = [];
      for (const leaf of entry.inputs.leaves) {
        if (resident.has(leaf.path[0])) setInput(wasm.memory.buffer, leaf, fixed);
        else pending.push(leaf);
      }
      let busy = false;
      return function run(args) {
        if (busy) throw new Error("Concurrent use of a QVR frame");
        busy = true;
        try {
          for (const k of Object.keys(args))
            if (!fields.has(k) || resident.has(k)) throw new TypeError("Unexpected input " + k);
          for (const leaf of pending) setInput(wasm.memory.buffer, leaf, args);
          const status = wasm[name](0, entry.inputs.size, entry.inputs.size + entry.outputs.size);
          if (status) {
            const id = (status >>> 8) - 1;
            const at = id < 0 ? "" : " at " + entry.instructions[id] + " #" + id;
            const reason = abi.status[status & 255];
            throw Object.assign(new RangeError(name + ": " + reason + at),
              {status, instruction: id, line: entry.line, module: entry.module});
          }
          return read(wasm.memory.buffer, entry);
        } finally { busy = false; }
      };
    }
  };
}
"""


def loader(manifest: str) -> str:
    """Bind the expected layout and module digest into the ES module.

    Parameters
    ----------
    manifest
        Canonical interface JSON.

    Returns
    -------
    str
        Self-contained browser loader.
    """
    return "const abi = JSON.parse(" + json.dumps(manifest) + ");\n" + _LOADER


def _type(frame: dict) -> str:
    """Describe nested record and tensor shapes for TypeScript.

    Parameters
    ----------
    frame
        One serialized frame layout.

    Returns
    -------
    str
        Structural type expression.
    """
    root: dict = {}
    for v in frame["leaves"]:
        k = v["kind"]
        rep = {
            "integer": "bigint",
            "truth": "boolean",
            "real": "number",
            "string": "string",
        }[k]
        if v["shape"]:
            array = {
                "integer": "BigInt64Array",
                "truth": "Uint8Array",
                "real": "Float64Array",
                "string": "string[]",
            }[k]
            rep = (
                "{data: " + array + ", shape: readonly " + json.dumps(v["shape"]) + "}"
            )
        if not v["path"]:
            return rep
        tree = root
        for key in v["path"][:-1]:
            tree = tree.setdefault(key, {})
        tree[v["path"][-1]] = rep
    return _record(root)


def _record(fields: dict) -> str:
    """Render a product type.

    Parameters
    ----------
    fields
        Nested field types.

    Returns
    -------
    str
        TypeScript object type.
    """
    return (
        "{"
        + ", ".join(
            json.dumps(k) + ": " + (_record(v) if isinstance(v, dict) else v)
            for k, v in fields.items()
        )
        + "}"
    )


def declarations(manifest: str) -> str:
    """Generate one typed overload per requested export.

    Parameters
    ----------
    manifest
        Versioned interface JSON.

    Returns
    -------
    str
        Type declarations paired with the loader.
    """
    text = ["export interface Compiled {"]
    for name, entry in json.loads(manifest)["exports"].items():
        inputs = _type(entry["inputs"])
        result = _type(entry["outputs"])
        if entry["mode"] in ("trace", "replay"):
            text.append(
                f'  traceEvent(name: "{name}", trace: {result}, index: number): '
                "{label: string; kind: string; value: number; module: string; line: number; "
                "staticSite: string; resumptionPath: number[]; dynamicPath: {scope: string; key: number|string}[]};"
            )
        text.append(
            f'  bind<K extends keyof {inputs} = never>(name: "{name}", fixed?: Pick<{inputs}, K>): (args: Omit<{inputs}, K>) => {result};'
        )
    return "\n".join(
        [
            *text,
            "}",
            "export function instantiate(bytes: Uint8Array | ArrayBuffer): Promise<Compiled>;",
            "",
        ]
    )
