// Whether to show debugging aids: DEV_MODE in config.js. Read on each call, so
// that tests can change it.
export function isDevMode() {
    return globalThis.window?.APP_CONFIG?.DEV_MODE === 'true';
}
