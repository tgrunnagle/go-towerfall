#!/bin/bash
# Checks the repository's markdown (run by `task docs:check`, from the repository root):
#   - every relative link in a tracked or new (not ignored) *.md file resolves to a file or
#     directory; anchors are not checked
#   - no link has a #L<n> line anchor, which goes stale as soon as the file changes
#   - every topic file (docs/architecture/<component>/*.md) is at most MAX_BYTES, starts with
#     "# <title>" and a header blockquote with **Covers**, **Code** and **Related**, and is
#     linked from docs/architecture/README.md
# Runs on the bash 3.2 macOS ships and uses only tools and flags macOS, Linux and Git Bash share.
set -eu

MAX_BYTES=25600
INDEX=docs/architecture/README.md
errors=0

fail() {
  echo "$1" >&2
  errors=$((errors + 1))
}

files=$(git ls-files --cached --others --exclude-standard -- '*.md')
[ -n "$files" ] || { echo "no markdown files found" >&2; exit 1; }

# One "<file>:<line>:<target>" per inline link outside fenced code blocks.
links=$(
  for f in $files; do
    awk -v f="$f" '
      { sub(/\r$/, "") }
      /^[ \t]*```/ { fence = !fence; next }
      fence { next }
      {
        line = $0
        while (match(line, /\]\([^) \t]+\)/)) {
          print f ":" FNR ":" substr(line, RSTART + 2, RLENGTH - 3)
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
  grep -q "]($rel)" "$INDEX" || fail "$f: not linked from $INDEX as ]($rel)"
done

if [ "$errors" -gt 0 ]; then
  echo "docs:check: $errors problem(s)" >&2
  exit 1
fi
echo "docs:check: $count links in $(echo "$files" | wc -l | tr -d ' ') markdown files, $topics topic files: OK"
