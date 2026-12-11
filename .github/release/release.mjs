// Runs semantic-release with the repository's .releaserc.json and writes what it
// decided to $GITHUB_OUTPUT: `version` (empty when nothing is released) and `sha`
// (the commit the release is cut from, empty with no release).
//
// Usage, from the repository root: node .github/release/release.mjs [--dry-run]
import { appendFileSync } from "node:fs";
import semanticRelease from "semantic-release";

const dryRun = process.argv.includes("--dry-run");
const result = await semanticRelease({ dryRun });

const version = result ? result.nextRelease.version : "";
const sha = result ? result.nextRelease.gitHead : "";

if (process.env.GITHUB_OUTPUT) {
  appendFileSync(process.env.GITHUB_OUTPUT, `version=${version}\nsha=${sha}\n`);
}
console.log(
  version
    ? `${dryRun ? "Planned" : "Released"} v${version} at ${sha}`
    : `No release${dryRun ? " planned" : ""}`,
);
