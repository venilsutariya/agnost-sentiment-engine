type Level = "info" | "warn" | "error" | "debug";

const colors: Record<Level, string> = {
  info: "\x1b[36m",
  warn: "\x1b[33m",
  error: "\x1b[31m",
  debug: "\x1b[90m",
};
const reset = "\x1b[0m";

function ts() {
  return new Date().toISOString().slice(11, 23);
}

function log(level: Level, scope: string, msg: string, meta?: unknown) {
  const color = colors[level];
  const prefix = `${color}[${ts()}] ${level.toUpperCase().padEnd(5)} ${scope}${reset}`;
  if (meta !== undefined) {
    console.log(prefix, msg, meta);
  } else {
    console.log(prefix, msg);
  }
}

export function createLogger(scope: string) {
  return {
    info: (msg: string, meta?: unknown) => log("info", scope, msg, meta),
    warn: (msg: string, meta?: unknown) => log("warn", scope, msg, meta),
    error: (msg: string, meta?: unknown) => log("error", scope, msg, meta),
    debug: (msg: string, meta?: unknown) => log("debug", scope, msg, meta),
  };
}
