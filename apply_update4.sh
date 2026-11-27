#!/usr/bin/env bash
# Self-contained fix for the combined_groups leak.
#   bash apply_update4.sh
# Patch embedded; nothing to download. Touches only splits.py and train.py.
set -euo pipefail
REPO="${SPECIAMP_REPO:-/shared/a2-public/abk/speciamp}"
say(){ printf '\n\033[1m%s\033[0m\n' "$*"; }
ok(){ printf '  [ok] %s\n' "$*"; }
die(){ printf '\n  [FAILED] %s\n\n' "$*" >&2; exit 1; }

say "1/4  Checking the repo"
[[ -d "$REPO/.git" ]] || die "No git repo at $REPO"
git config --global --add safe.directory "$REPO" 2>/dev/null || true
cd "$REPO"
CURRENT=$(git rev-parse --short HEAD)
echo "    current HEAD: $CURRENT"
if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
    git status --short --untracked-files=no | sed 's/^/      /'
    die "Uncommitted changes to tracked files. Stash them: git stash"
fi
ok "tracked files clean"
if grep -q "connected components of the bipartite" src/speciamp/models/splits.py 2>/dev/null; then
    ok "already applied"; exit 0
fi

say "2/4  Applying the embedded patch"
PATCH=$(mktemp); trap 'rm -f "$PATCH"' EXIT
base64 -d <<'PATCH_EOF' | gunzip > "$PATCH"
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
PATCH_EOF
BYTES=$(wc -c < "$PATCH")
[[ "$BYTES" -gt 500 ]] || die "patch decoded to $BYTES bytes; truncated"
ok "decoded ($BYTES bytes)"
git apply --3way --whitespace=nowarn "$PATCH" 2>/tmp/.a4 || {
    sed 's/^/    /' /tmp/.a4 >&2; die "patch did not apply cleanly"; }
ok "applied"

say "3/4  Verifying the leak is closed"
export PYTHONPATH="$REPO/src:${PYTHONPATH:-}"
python - <<'PY'
from speciamp.models.splits import combined_groups, peptide_cluster_groups
seqs=["AAAACCCCGGGG","AAAACCCCGGGG","WWWWYYYYFFFF","WWWWYYYYFFFF"]
sp=["Listeria monocytogenes","Escherichia coli"]*2
c=combined_groups(seqs,sp); p=peptide_cluster_groups(seqs)
for s in set(seqs):
    idx=[i for i,x in enumerate(seqs) if x==s]
    assert len({c[i] for i in idx})==1, "peptide STILL split across groups"
assert len(set(c))<=len(set(p)), "joint grouping must coarsen, not refine"
print(f"  peptide groups {sorted(set(p))} -> joint {sorted(set(c))}")
print("  no peptide crosses a group boundary")
PY
ok "verified"

say "4/4  Committing"
git add -A
git -c user.email=noreply@anthropic.com -c user.name="Claude" commit -q -m \
"Fix combined_groups: it was leaking, not tightening

--grouping both reported R2 0.42 against 0.16 for --grouping peptide, with
max_train_test_identity 1.0. A stricter split cannot raise a score; that was
the leak. Grouping by the (peptide cluster, organism) PAIR put the same
peptide in two groups, so a fold boundary could place an identical sequence on
both sides -- the exact leak the module exists to prevent.

Replaced with connected components of the bipartite peptide/organism graph,
the only construction where neither can cross a fold. Joint grouping is now
necessarily a coarsening of peptide grouping, and a densely crossed dataset
collapses to one component, which train.py now detects and reports as the data
refusing the claim.

Report the --grouping peptide numbers: xgboost RMSE 0.640, R2 0.160. The
R2 0.416 from --grouping both must not be quoted."
ok "committed $(git rev-parse --short HEAD)"

cat <<EOF

==============================================================
 Updated.  $CURRENT -> $(git rev-parse --short HEAD)

 Re-run the honest baseline:
   cd $REPO
   export PYTHONPATH=\$PWD/src
   python scripts/train.py --grouping peptide --n-splits 5
   python scripts/train.py --grouping both    --n-splits 5
==============================================================
EOF
