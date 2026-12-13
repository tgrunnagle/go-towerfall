// Settings from config.js, which each deployment generates

// Whether to show debugging aids. Read on each call, so that tests can change it.
export function isDevMode() {
    return globalThis.window?.APP_CONFIG?.DEV_MODE === 'true';
}
