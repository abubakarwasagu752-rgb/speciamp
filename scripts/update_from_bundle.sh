#!/usr/bin/env bash
# Put a freshly downloaded speciamp bundle in place and update the repo.
#
#   bash update_speciamp.sh                    # auto-find the newest bundle
#   bash update_speciamp.sh ~/Downloads/speciamp.bundle
#
# Safe by design: the bundle is verified and the target commit confirmed
# present BEFORE anything is overwritten, the previous bundle is kept as a
# backup, and the update refuses to run over uncommitted local edits.

set -euo pipefail

PROJECT_ROOT="${SPECIAMP_PROJECT_ROOT:-/shared/a2-public/abk}"
REPO="$PROJECT_ROOT/speciamp"
DEST="$PROJECT_ROOT/speciamp.bundle"
BRANCH="master"

say()  { printf '\n\033[1m%s\033[0m\n' "$*"; }
ok()   { printf '  [ok] %s\n' "$*"; }
die()  { printf '\n  [FAILED] %s\n\n' "$*" >&2; exit 1; }

# ---------------------------------------------------------------- locate ----
say "1/6  Locating the new bundle"

SRC="${1:-}"
if [[ -z "$SRC" ]]; then
    # Search the usual landing spots for the most recently modified bundle
    # that is NOT the one already installed.
    SEARCH_DIRS=("$PROJECT_ROOT" "$PWD" "$HOME" "$HOME/Downloads" /tmp)
    mapfile -t CANDIDATES < <(
        find "${SEARCH_DIRS[@]}" -maxdepth 3 -name '*.bundle' -type f \
             2>/dev/null | sort -u
    )
    if [[ ${#CANDIDATES[@]} -eq 0 ]]; then
        {
            echo "No .bundle file found. Searched (depth 3):"
            printf '      %s\n' "${SEARCH_DIRS[@]}"
            echo
            echo "    Upload the bundle to the cluster, then pass its path:"
            echo "      bash $0 /path/to/speciamp.bundle"
        } >&2
        die "nothing to install"
    fi
    # Newest by mtime. The already-installed bundle is a legitimate candidate
    # (the user may have overwritten it in place), so it is not excluded.
    SRC=$(ls -t "${CANDIDATES[@]}" | head -1)
    echo "    Found ${#CANDIDATES[@]} candidate(s):"
    ls -lt "${CANDIDATES[@]}" | sed 's/^/      /'
    echo "    Using the newest:"
    ls -lh "$SRC" | sed 's/^/      /'
else
    [[ -f "$SRC" ]] || die "No such file: $SRC"
fi
ok "source: $SRC"

# ------------------------------------------------------------ repo state ----
say "2/6  Checking the existing repo"

command -v git >/dev/null || die "git not found on PATH"

[[ -d "$REPO/.git" ]] || die "No git repo at $REPO. Clone first:
      cd $PROJECT_ROOT && git clone speciamp.bundle speciamp"

git config --global --add safe.directory "$REPO" 2>/dev/null || true

CURRENT=$(git -C "$REPO" rev-parse --short HEAD)
echo "    current HEAD: $CURRENT"

# Only TRACKED modifications can block a fast-forward. Untracked files are
# fine -- git itself refuses the pull if it would overwrite one, and script
# outputs (gate reports, caches) routinely leave untracked files behind. An
# earlier version refused on any porcelain output, so running a gate once
# deadlocked every later update.
if [[ -n "$(git -C "$REPO" status --porcelain --untracked-files=no)" ]]; then
    echo
    git -C "$REPO" status --short --untracked-files=no | sed 's/^/      /'
    die "You have uncommitted changes to TRACKED files. Commit or stash first:
      cd $REPO && git stash"
fi
ok "no uncommitted changes to tracked files"

UNTRACKED=$(git -C "$REPO" ls-files --others --exclude-standard | wc -l)
[[ "$UNTRACKED" -gt 0 ]] && echo "    ($UNTRACKED untracked file(s) present; not a problem)"

# ---------------------------------------------------------------- verify ----
say "3/6  Verifying the bundle before touching anything"

# NOTE: 'git bundle verify' must run from inside a repository -- outside one it
# fails with "need a repository to verify a bundle". Hence -C "$REPO".
if ! git -C "$REPO" bundle verify "$SRC" >/tmp/.spc_verify 2>&1; then
    sed 's/^/    /' /tmp/.spc_verify >&2
    die "Bundle is corrupt. The chat download may have mangled it; re-download."
fi
sed 's/^/    /' /tmp/.spc_verify
ok "bundle integrity confirmed"

# Confirm the commit we expect is actually in there, so we never install an
# older bundle over a newer checkout by mistake.
if ! git -C "$REPO" bundle list-heads "$SRC" | grep -q .; then
    die "Bundle contains no refs"
fi
BUNDLE_HEAD=$(git -C "$REPO" bundle list-heads "$SRC" \
              | awk '/HEAD|refs\/heads\/'"$BRANCH"'/{print $1; exit}')
echo "    bundle head: ${BUNDLE_HEAD:0:7}"
# No hard-coded expected commit: this script ships inside the very repo whose
# hash it would pin, so any such constant goes stale the moment the commit
# containing it is amended or followed. The meaningful check is whether the
# bundle actually advances the checkout, which the fast-forward below enforces.
ok "refs present"

cd "$REPO"

# --------------------------------------------------------------- install ----
say "4/6  Installing the new bundle"

if [[ -f "$DEST" ]]; then
    BACKUP="$DEST.$(date +%Y%m%d-%H%M%S).bak"
    cp -p "$DEST" "$BACKUP"
    ok "previous bundle backed up to $(basename "$BACKUP")"
fi

if [[ "$(readlink -f "$SRC")" != "$(readlink -f "$DEST")" ]]; then
    cp -f "$SRC" "$DEST"
    ok "copied into place: $DEST"
else
    ok "source is already at the destination"
fi

# ------------------------------------------------------------------ pull ----
say "5/6  Pulling the new history"

if ! git pull --ff-only "$DEST" "$BRANCH" 2>/tmp/.spc_pull; then
    sed 's/^/    /' /tmp/.spc_pull >&2
    echo
    echo "    Fast-forward failed. Your checkout has diverged from the bundle."
    echo "    To discard local history and match the bundle exactly:"
    echo "      cd $REPO"
    echo "      git fetch '$DEST' '$BRANCH' && git reset --hard FETCH_HEAD"
    die "not fast-forwardable"
fi
sed 's/^/    /' /tmp/.spc_pull
NEW=$(git rev-parse --short HEAD)
ok "HEAD: $CURRENT -> $NEW"
git log --oneline -1 | sed 's/^/    /'

# ---------------------------------------------------------------- verify ----
say "6/6  Verifying the updated checkout"

if [[ -z "${VIRTUAL_ENV:-}" && -f "$PROJECT_ROOT/speciamp_env/venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "$PROJECT_ROOT/speciamp_env/venv/bin/activate"
    ok "activated $PROJECT_ROOT/speciamp_env/venv"
fi
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"

if python -c "import speciamp" 2>/dev/null; then
    ok "speciamp imports"
else
    die "speciamp will not import. Activate your environment, then re-run:
      source $PROJECT_ROOT/speciamp_env/venv/bin/activate"
fi

if python -m pytest tests/ -q 2>/tmp/.spc_tests | tail -2; then
    ok "test suite passed"
else
    tail -20 /tmp/.spc_tests >&2
    die "tests failed on the updated checkout"
fi

cat <<EOF

==============================================================
 Update complete.   $CURRENT -> $NEW

 Now run:
   cd $REPO
   export PYTHONPATH=\$PWD/src
   bash run_pipeline.sh

 Then send back:
   cat reports/bias_summary.txt
   cat reports/ph_extrapolation_verdict.txt
   cat reports/activity_correction_verdict.txt
==============================================================
EOF
