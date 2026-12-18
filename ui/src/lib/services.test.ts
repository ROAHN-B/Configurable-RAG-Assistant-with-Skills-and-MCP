import { describe, expect, it } from "vitest";
import { isOn, pollDelayMs, statusText } from "./services";
import type { ServiceInfo } from "./types";

const svc = (over: Partial<ServiceInfo> = {}): ServiceInfo => ({
  name: "mcp", label: "MCP server", state: "stopped", running: false, pid: null, url: null, error: null, log: [], ...over,
});

describe("services", () => {
  it("is on while starting or running", () => {
    expect(isOn(svc({ state: "starting" }))).toBe(true);
    expect(isOn(svc({ state: "running" }))).toBe(true);
    expect(isOn(svc({ state: "failed" }))).toBe(false);
    expect(isOn(svc())).toBe(false);
  });
  it("polls quickly while something changes", () => {
    expect(pollDelayMs([svc()], false)).toBe(5000);
    expect(pollDelayMs([svc()], true)).toBe(1000);
    expect(pollDelayMs([svc({ state: "starting" })], false)).toBe(1000);
  });
  it("describes each state", () => {
    expect(statusText(svc())).toBe("Off");
    expect(statusText(svc({ state: "starting" }))).toBe("Starting...");
    expect(statusText(svc({ state: "starting", log: ["Downloading..."] }))).toBe("Downloading...");
    expect(statusText(svc({ state: "starting", error: "MCP Inspector did not become ready in 30 s." }))).toBe("MCP Inspector did not become ready in 30 s.");
    expect(statusText(svc({ state: "running", url: "http://127.0.0.1:8765/mcp" }))).toBe("Running at http://127.0.0.1:8765/mcp");
    expect(statusText(svc({ name: "inspector", state: "running" }))).toBe("Running");
    expect(statusText(svc({ state: "failed", error: "boom" }))).toBe("boom");
    expect(statusText(svc({ error: "MCP_HTTP_TOKEN is not set" }))).toBe("MCP_HTTP_TOKEN is not set");
  });
});