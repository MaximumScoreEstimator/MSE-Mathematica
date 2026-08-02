# Publishing this release

Everything below is intentionally left for a human to run — nothing has
been pushed. The local history HAS been rewritten (git filter-repo) to
remove ~2.4 GiB of accidentally committed venv blobs, and filter-repo
removed the `origin` remote as a safety measure.

Backups made before surgery (delete them once you're satisfied):
- `../MSE-Mathematica-backup.bundle`      (pre-restructure, all refs)
- `../MSE-Mathematica-prerewrite.bundle`  (post-restructure, pre-rewrite)

## Checklist

1. Verify: `git log --oneline | head`, `python/README.md` test commands all
   green, `git count-objects -vH` (size-pack should be tens of MB, not GiB).
2. Re-add the remote:
   `git remote add origin git@github.com:tchronis/MSE-Mathematica.git`
3. Force-push every branch and tag (REWRITES the remote history — any other
   clone of this repo must be re-cloned afterwards):
   `git push --force --all origin && git push --force --tags origin`
4. Merge `maximization-impro` into `master` (locally or via PR) and tag:
   `git tag -a v1.0.0 -m "Python GPU toolkit + gpumax.m bridge" && git push origin v1.0.0`
5. Old checkouts/clones elsewhere: re-clone; do not pull across the rewrite.
