"use client";
// Sidebar switches that start and stop the MCP server and the MCP Inspector (needs PROCESS_CONTROL=1 on the API).
import { useCallback, useEffect, useState } from "react";
import { ApiError, controlService, getServices } from "../lib/api";
import { isOn, pollDelayMs, statusText } from "../lib/services";
import type { ServiceInfo } from "../lib/types";

export function Services() {
  const [enabled, setEnabled] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [services, setServices] = useState<ServiceInfo[]>([]);
  const [pending, setPending] = useState<string | null>(null);
  const [problem, setProblem] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const body = await getServices();
      setEnabled(body.enabled);
      setServices(body.services);
    } catch {
      setEnabled(false); // API down or token wrong: the rest of the page already reports that
      setServices([]);
    } finally {
      setLoaded(true);
    }
  }, []);

  // Ask once on mount, then again after each answer: quickly while something is starting, slowly otherwise.
  // Each answer is a new `services` array, so this effect runs again and schedules the next check.
  useEffect(() => {
    const timer = setTimeout(refresh, loaded ? pollDelayMs(services, pending !== null) : 0);
    return () => clearTimeout(timer);
  }, [refresh, loaded, services, pending]);

  async function toggle(service: ServiceInfo) {
    setProblem(null);
    setPending(service.name);
    try {
      await controlService(service.name, isOn(service) ? "stop" : "start");
    } catch (error) {
      setProblem(error instanceof ApiError ? error.message : "Could not reach the API.");
    } finally {
      setPending(null);
      await refresh();
    }
  }

  if (!enabled) return null;
  return (
    <div className="side-group">
      <div className="picker-title">MCP</div>
      {services.map((service) => (
        <div key={service.name} className="service">
          <div className="service-row">
            <span id={`svc-${service.name}`}>{service.label}</span>
            <button
              type="button"
              role="switch"
              aria-checked={isOn(service)}
              aria-labelledby={`svc-${service.name}`}
              className="switch"
              disabled={pending !== null}
              onClick={() => toggle(service)}
            >
              <span className="knob" />
            </button>
          </div>
          <div className={service.state === "failed" ? "hint bad" : "hint"}>{statusText(service)}</div>
          {service.name === "inspector" && service.state === "running" && service.url && (
            <a className="service-link" href={service.url} target="_blank" rel="noopener noreferrer">
              Open the Inspector
            </a>
          )}
        </div>
      ))}
      {problem && <div className="banner">{problem}</div>}
    </div>
  );
}