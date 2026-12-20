#!/bin/bash
# Checks the repository's markdown (run by `task docs:check`, from the repository root):
#   - every relative link in a tracked or new (not ignored) *.md file resolves to a file or
#     directory; anchors are not checked
#   - no link has a #L<n> line anchor, which goes stale as soon as the file changes
#   - every topic file (docs/architecture/<component>/*.md) is at most MAX_BYTES, starts with
#     "# <title>" and a header blockquote with **Covers**, **Code** and **Related**, and is
#     linked from docs/architecture/README.md
# Links are inline links, [text](target) or [text](target "title"), outside fenced code blocks
# (``` or ~~~) and inline code spans. Not supported: reference-style links, a target with
# parentheses or spaces, and percent-encoded targets (%20); no markdown file here uses them.
# Runs on the bash 3.2 macOS ships and uses only tools and flags macOS, Linux and Git Bash share.
set -eu

MAX_BYTES=25600
INDEX=docs/architecture/README.md
errors=0

fail() {
  echo "$1" >&2
  errors=$((errors + 1))
}

# sort -u: during a merge, an unmerged file is listed once per stage
files=$(git ls-files --cached --others --exclude-standard -- '*.md' | sort -u)
[ -n "$files" ] || { echo "no markdown files found" >&2; exit 1; }

# One "<file>:<line>:<target>" per inline link outside fenced code blocks and code spans.
# A fence closes only on the character it opened with, at least as many times, and nothing
# after it.
links=$(
  for f in $files; do
    awk -v f="$f" '
      {
        sub(/\r$/, "")
        if (match($0, /^[ \t]*(```+|~~~+)/)) {
          run = substr($0, RSTART, RLENGTH)
          sub(/^[ \t]*/, "", run)
          if (!fence) { fence = 1; fch = substr(run, 1, 1); flen = length(run); next }
          if (substr(run, 1, 1) == fch && length(run) >= flen &&
              substr($0, RSTART + RLENGTH) ~ /^[ \t]*$/) fence = 0
          next
        }
        if (fence) next
        line = $0
        gsub(/`[^`]*`/, "", line)
        while (match(line, /\]\([^) \t]+([ \t]+"[^"]*")?\)/)) {
          target = substr(line, RSTART + 2, RLENGTH - 3)
          sub(/[ \t].*/, "", target)
          print f ":" FNR ":" target
          line = substr(line, RSTART + RLENGTH)
        }
      }' "$f"
  done
)

count=0
while IFS= read -r entry; do
  [ -n "$entry" ] || continue
  file=${entry%%:*}
  rest=${entry#*:}
  line=${rest%%:*}
  target=${rest#*:}
  count=$((count + 1))
  case $target in
    *'#L'[0-9]*) fail "$file:$line: line anchor in $target (link the file and name the symbol)" ;;
  esac
  # Leave out URLs (http:, mailto:, ...) and anchors within the same file
  case $target in
    [a-zA-Z]*:*|'#'*) continue ;;
  esac
  path=${target%%#*}
  path=${path%%\?*}
  case $path in
    /*) resolved=".$path" ;;
    *)
      case $file in
        */*) resolved="${file%/*}/$path" ;;
        *) resolved="$path" ;;
      esac ;;
  esac
  [ -e "$resolved" ] || fail "$file:$line: broken link $target"
done <<EOF
$links
EOF

topics=0
for f in $files; do
  case $f in
    docs/architecture/*/*.md) ;;
    *) continue ;;
  esac
  topics=$((topics + 1))
  # Count bytes without carriage returns, so a CRLF checkout measures what git stores
  size=$(tr -d '\r' < "$f" | wc -c | tr -d ' ')
  if [ "$size" -gt "$MAX_BYTES" ]; then
    fail "$f: $size bytes, over the cap of $MAX_BYTES; split it into topic files"
  fi
  missing=$(awk '
    { sub(/\r$/, "") }
    NR == 1 { if ($0 !~ /^# /) { notitle = 1; exit } next }
    NR == 2 && $0 == "" { next }
    /^>/ { if ($0 ~ /\*\*Covers\*\*:/) c = 1; if ($0 ~ /\*\*Code\*\*:/) k = 1
           if ($0 ~ /\*\*Related\*\*:/) r = 1; next }
    { exit }
    END {
      if (notitle) { print "a \"# <title>\" first line"; exit }
      if (!c) print "**Covers**"; if (!k) print "**Code**"; if (!r) print "**Related**"
    }
  ' "$f" | tr '\n' ' ' | sed 's/ $//')
  [ -z "$missing" ] || fail "$f: header blockquote after the title lacks: $missing"
  rel=${f#docs/architecture/}
  grep -qF -e "]($rel)" -e "](./$rel)" -e "]($rel#" "$INDEX" ||
    fail "$f: not linked from $INDEX as ]($rel)"
done

if [ "$errors" -gt 0 ]; then
  echo "docs:check: $errors problem(s)" >&2
  exit 1
fi
echo "docs:check: $count links in $(echo "$files" | wc -l | tr -d ' ') markdown files, $topics topic files: OK"
