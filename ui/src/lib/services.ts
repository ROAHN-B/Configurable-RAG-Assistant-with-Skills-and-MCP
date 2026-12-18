// Small rules for the MCP server / Inspector switches in the sidebar.
import type { ServiceInfo } from "./types";

/** Keep asking the API while something is starting up; otherwise a slow background check is enough. */
export function pollDelayMs(services: ServiceInfo[], pending: boolean): number {
  return pending || services.some((s) => s.state === "starting") ? 1000 : 5000;
}

/** A switch is on while the process is starting or running. */
export function isOn(service: ServiceInfo): boolean {
  return service.state === "starting" || service.state === "running";
}

/** One line under the switch. */
export function statusText(service: ServiceInfo): string {
  switch (service.state) {
    case "starting":
       return service.error ?? service.log[service.log.length - 1] ?? "Starting...";;
    case "running":
      return service.name === "mcp" && service.url ? `Running at ${service.url}` : "Running";
    case "failed":
      return service.error ?? "Stopped unexpectedly.";
    default:
      return service.error ?? "Off";
  }
}