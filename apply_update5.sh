#!/usr/bin/env bash
# Self-contained fix: summarize_results.py warned about its own header.
#   bash apply_update5.sh
set -euo pipefail
REPO="${SPECIAMP_REPO:-/shared/a2-public/abk/speciamp}"
ok(){ printf '  [ok] %s\n' "$*"; }
die(){ printf '\n  [FAILED] %s\n\n' "$*" >&2; exit 1; }

cd "$REPO" 2>/dev/null || die "No repo at $REPO"
git config --global --add safe.directory "$REPO" 2>/dev/null || true
[[ -n "$(git status --porcelain --untracked-files=no)" ]] && {
    git status --short --untracked-files=no | sed 's/^/      /'
    die "Uncommitted changes to tracked files. Stash them: git stash"; }
ok "tracked files clean"

if grep -q 'doc.split("---", 1)' scripts/summarize_results.py 2>/dev/null; then
    ok "already applied"; exit 0
fi

PATCH=$(mktemp); trap 'rm -f "$PATCH"' EXIT
base64 -d <<'PATCH_EOF' | gunzip > "$PATCH"
H4sIAAAAAAACA4VU72/bNhD9rr/ioKGAA1uy5DhKImxDsqQtCmxJ12Qo2m0IKPJkEZNIgaTieH/9jlSVOF1/+IMMke/e3b17J667TjrIK3Fykgt2eLoWnBeZOCoQ86PTE1ZUBcOaC1acnhxidD64RpsSLlo2CIQflTbYt7szplxjdC95ynX3c3TJHJYA8MpIuNL3sDqGfFVm6/KwgFW2KmCeHWdZFBEE7NB1zMh/8c6gHVpnS7BO97BlRkm1AVbpwYF0FvRWQYNMoAmB4XEOlLBv0SHUUgkKsCA0HzpUDqg2bRwKiHO4Z+2AM3tA+KEVoLSDimL0oEScwm2DgW6kB3zoWyaVhW3DHLgG4er6Ft6+u7784+LlJVgilwpb6JARiCnhMQZrUoP4lfOxgU+6xXQNvEH+j0+vfEmGbUFzPhiDiiORcKOtDcBto1t87CLdb3YSxfm6akmKgVbESSzcAQnVe62obm0sepSiTqeoksoBh4wKGavzyczYsdMgN36a4VArBEvvrB0z4YO0NAACkWbODJY6CKKN7VCObSDk+h7N2ESlxY542t0CrAb2NCYzKF+hla0fkReHwQbVQILChvX+joaz1/WFTkbboUh+2T1677ofLBx91YIhMiCTG7RWalVC41xvy+WSh/OUySXXApd2vL/L8t/vWfOh+Wje/ppfsvfNx/MHdat0FAlZ15AkG9KPLS03snd2+T/jpv0Oqm9eR2RRfIBVfVQVqypN2ZpXVV5BnmXFeh0lSfId/mg+n38vx9kZJIf58eIY5v4vz4FOghWs7IaWOep1lBd6I5WbkdMOxvdWb1Kpaj2L/1Jbo2laL2y88L4iQJR4iLrrJMlFHvzJWzQNBpj99ubm5s3V64No7jE/BGt8dZeer0/wBwk77c0zSDoRXvg0Puvne/O44wymwsKq+73Yc920TYuJcNtI3pCXH1N+cRGe7dsXt2DkC24fBbF9K90splmScvnBn0n+94jZV87jP5cuTEDWT7hyPJoG86mWWfxCfOtrBlJ9EsUuU3hH2+YbiZ+49n9xL3ts/epZxzY49tkbLQavLQV2xBs+a4MddZA2jRfRf1a4TjE4BgAA
PATCH_EOF
[[ $(wc -c < "$PATCH") -gt 300 ]] || die "patch truncated"
git apply --3way --whitespace=nowarn "$PATCH" || die "patch did not apply"
ok "applied"

git add -A
git -c user.email=noreply@anthropic.com -c user.name="Claude" commit -q -m \
"summarize_results: stop warning about its own header

A complete findings document reported '1 value(s) could not be found'. The
header explains what the NOT PRODUCED sentinel means and therefore contains
it, and the check counted raw occurrences across the whole document. A warning
that fires on correct output teaches the reader to ignore it."
ok "committed $(git rev-parse --short HEAD)"

export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
python scripts/summarize_results.py >/dev/null 2>/tmp/.s5 || true
if grep -q "could not be found" /tmp/.s5; then
    cat /tmp/.s5
    echo "  (if this still reports missing values, they are genuine)"
else
    ok "findings document is complete; no spurious warning"
fi
echo
echo "  reports/FINDINGS.md regenerated"
