/** Checks that must pass before the web server starts (spec 02, section 9). */

const MIN_SECRET_BYTES = 32;

/** Throws when the environment is not safe to start with. The message never contains a value. */
export function checkEnvironment(env: Record<string, string | undefined>): void {
  const runMode = env.RUN_MODE ?? "local";
  if (runMode !== "local" && runMode !== "hosted") {
    throw new Error("RUN_MODE must be 'local' or 'hosted'");
  }

  const required = ["API_JWT_SECRET", "AUTH_SECRET"];
  if (runMode === "hosted") {
    required.push("VISITOR_TICKET_SECRET", "VISITOR_HASH_SECRET");
  }

  for (const name of required) {
    const value = env[name]?.trim() ?? "";
    if (value === "") {
      throw new Error(`${name} is empty`);
    }
    if (new TextEncoder().encode(value).length < MIN_SECRET_BYTES) {
      throw new Error(`${name} is shorter than ${MIN_SECRET_BYTES} bytes`);
    }
  }
}
