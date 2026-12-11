#!/bin/sh
# Fetch depth-1 source at the pinned commit; use a configured trusted mirror or try the official repository first.
set -eu
DIR=$1
REPO=$2
REF=$3
fetch_git() {
    timeout --kill-after=15s "${GIT_FETCH_TIMEOUT:-900}s" git "$@"
}
git init "$DIR"
git -C "$DIR" remote add origin "$REPO"
if [ -n "${GIT_MIRROR_BASE:-}" ]; then
    NAME=$(basename "$REPO")
    if fetch_git -C "$DIR" fetch --depth 1 "$GIT_MIRROR_BASE/$NAME" "$REF"; then
        git -C "$DIR" checkout --detach FETCH_HEAD
        test "$(git -C "$DIR" rev-parse HEAD)" = "$REF"
        exit 0
    fi
fi
for R in "$REPO" "https://ghfast.top/$REPO" "https://gh-proxy.com/$REPO"; do
    git -C "$DIR" remote set-url origin "$R"
    n=0
    while [ "$n" -lt 4 ]; do
        if fetch_git -C "$DIR" -c http.version=HTTP/1.1 \
               -c http.lowSpeedLimit=100 -c http.lowSpeedTime=300 \
               fetch --depth 1 origin "$REF"; then
            git -C "$DIR" checkout --detach FETCH_HEAD
            test "$(git -C "$DIR" rev-parse HEAD)" = "$REF"
            echo "fetched $REF via $R"
            exit 0
        fi
        n=$((n+1))
        echo "fetch retry $n via $R"
        sleep 5
    done
done
echo "FAIL: all remotes exhausted for $REF" >&2
exit 1
