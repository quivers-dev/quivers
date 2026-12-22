import {loadQuivers} from "./runtime.js";

try {
  const response = await fetch(new URL("example.py", import.meta.url));
  if (!response.ok) throw new Error("Could not load example.py");
  const py = await loadQuivers();
  py.runPython("torch.set_default_dtype(torch.float64)");
  py.runPython(await response.text());
  const run = py.runPython("run_example");
  self.onmessage = async ({data}) => {
    try {
      self.postMessage({result: JSON.parse(await run.callPromising(JSON.stringify(data)))});
    } catch (error) {
      self.postMessage({error: String(error)});
    }
  };
  self.postMessage({ready: true});
} catch (error) {
  self.postMessage({error: String(error)});
}
