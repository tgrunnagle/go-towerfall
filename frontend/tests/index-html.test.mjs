import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';

const html = readFileSync(new URL('../public/index.html', import.meta.url), 'utf8');

// The build appends the React bundle to the head as a deferred script. Deferred and
// module scripts run in document order, so a later tag runs after React has mounted.
test('the game module loads in the head, before the React bundle', () => {
    const script = html.indexOf('/GameModule.js');
    assert.notEqual(script, -1);
    assert.ok(script < html.indexOf('</head>'));
});
