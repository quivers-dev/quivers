import {BaseKernel} from "@jupyterlite/services/kernel/base";
import {KernelMessage} from "@jupyterlab/services";
import bridge from "./notebook.py";

export {KernelMessage};

// JupyterLite handles envelopes, history, busy/idle status and reply channels.
// The same QuiversKernel instance owns every cell in a notebook.
export class QuiversKernel extends BaseKernel {
  constructor(runtime, options) {
    super(options);
    runtime.runPython(bridge);
    this.dispatch = runtime.runPython("_notebook()");
  }
  async request(kind, content) {
    const raw = await this.dispatch.callPromising(kind, JSON.stringify(content), this.executionCount);
    const [reply, events] = JSON.parse(raw);
    for (const [type, event] of events) {
      if (type === "stream") this.stream(event);
      else if (type === "error") this.publishExecuteError(event);
      else throw Error("Unexpected kernel event " + type);
    }
    return reply;
  }
  kernelInfoRequest() { return this.request("kernel_info", {}); }
  executeRequest(content) { return this.request("execute", content); }
  inspectRequest(content) { return this.request("inspect", content); }
  completeRequest(content) { return this.request("complete", content); }
  isCompleteRequest(content) { return this.request("is_complete", content); }
}
