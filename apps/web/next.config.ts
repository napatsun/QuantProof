import type { NextConfig } from "next";
import { PHASE_DEVELOPMENT_SERVER, PHASE_PRODUCTION_SERVER } from "next/constants";

import { checkEnvironment } from "./lib/startup";

export default function config(phase: string): NextConfig {
  // Servers only: `next build` must work without secrets.
  if (phase === PHASE_DEVELOPMENT_SERVER || phase === PHASE_PRODUCTION_SERVER) {
    checkEnvironment(process.env);
  }
  // Do not let `next dev` write an AGENTS.md into the repo.
  return { agentRules: false, experimental: { agentUpgrade: false } };
}
