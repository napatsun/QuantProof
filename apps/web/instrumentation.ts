import { checkEnvironment } from "./lib/startup";

/** Covers hosts such as Vercel, which start the server without loading next.config.ts. */
export function register(): void {
  checkEnvironment(process.env);
}
