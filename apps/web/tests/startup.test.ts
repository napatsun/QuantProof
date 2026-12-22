import { spawnSync } from "node:child_process";
import path from "node:path";

import { describe, expect, it } from "vitest";

import { checkEnvironment } from "../lib/startup";

const GOOD = "g".repeat(32);
const REQUIRED = {
  local: ["API_JWT_SECRET", "AUTH_SECRET"],
  hosted: ["API_JWT_SECRET", "AUTH_SECRET", "VISITOR_TICKET_SECRET", "VISITOR_HASH_SECRET"],
};

function environment(mode: keyof typeof REQUIRED): Record<string, string> {
  return { RUN_MODE: mode, ...Object.fromEntries(REQUIRED[mode].map((name) => [name, GOOD])) };
}

describe.each(["local", "hosted"] as const)("RUN_MODE=%s", (mode) => {
  it("accepts secrets of exactly 32 bytes", () => {
    expect(() => checkEnvironment(environment(mode))).not.toThrow();
  });

  it.each(REQUIRED[mode])("refuses a bad %s", (name) => {
    const short = "x".repeat(31);
    const env = environment(mode);
    expect(() => checkEnvironment({ ...env, [name]: undefined })).toThrow(`${name} is empty`);
    expect(() => checkEnvironment({ ...env, [name]: "" })).toThrow(`${name} is empty`);
    expect(() => checkEnvironment({ ...env, [name]: " ".repeat(40) })).toThrow(`${name} is empty`);
    // The exact message, so the value cannot be in it.
    expect(() => checkEnvironment({ ...env, [name]: short })).toThrow(
      new Error(`${name} is shorter than 32 bytes`),
    );
  });
});

it("counts bytes, not characters", () => {
  const thai = "ก".repeat(11); // 33 bytes
  expect(() => checkEnvironment({ API_JWT_SECRET: thai, AUTH_SECRET: thai })).not.toThrow();
});

it("refuses an unknown RUN_MODE", () => {
  expect(() => checkEnvironment({ ...environment("local"), RUN_MODE: "Hosted" })).toThrow("RUN_MODE");
});

it("next dev exits when a secret is too short", { timeout: 30_000 }, () => {
  const web = path.resolve(import.meta.dirname, "..");
  const short = "x".repeat(31);
  const result = spawnSync(
    process.execPath,
    ["node_modules/next/dist/bin/next", "dev", "--hostname", "127.0.0.1", "--port", "0"],
    {
      cwd: web,
      env: { ...process.env, ...environment("local"), AUTH_SECRET: short, NODE_ENV: "development" },
      encoding: "utf8",
      timeout: 25_000,
    },
  );
  const output = result.stdout + result.stderr;
  expect(output).toContain("AUTH_SECRET is shorter than 32 bytes");
  expect(output).not.toContain(short);
  expect(result.status).toBeGreaterThan(0);
});
