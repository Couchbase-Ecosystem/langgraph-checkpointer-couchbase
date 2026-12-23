# Agent Notes

- Packaging uses hatch/pip (`pyproject.toml`, `hatchling`). Do not add a lockfile or switch package managers.
- PR validation is `.github/workflows/ci.yaml`: it starts a Couchbase container, creates the bucket/scope, creates the recommended indexes, runs `pytest tests/test_documents.py tests/test_auth.py tests/test_jwt_harness.py tests/test_checkpointer.py tests/test_conformance.py tests/test_python_version_guard.py`, then `hatch build`. List new test files there explicitly; plain `pytest tests/` would pick up `agent_e2e_test.py`.
- `.github/workflows/lint.yaml` runs `ruff check .`, `ruff format --check .` and `mypy` (package only), configured in `pyproject.toml`. Before pushing, install with `pip install -e . --group lint` (pip 25.1+) and run all three. The tools are pinned in the `lint` dependency group. Keep purely mechanical reformatting in its own commit and list it in `.git-blame-ignore-revs`.
- Local validation needs a Couchbase cluster with an existing bucket and scope (see "Running the Tests" in `README.md`). The saver creates its own collections but not indexes; without the README indexes, sequential-scan reads can miss just-written checkpoints and tests flake.
- `CouchbaseSaver` (sync) and `AsyncCouchbaseSaver` (async) are thin I/O adapters. Document keys, document fields, SQL++ statements, and row decoding live in `langgraph_checkpointer_couchbase/_documents.py`; change them there so both savers stay in step, and cover changes in `tests/test_documents.py` (no cluster needed). The savers run every query as a prepared statement (`adhoc=False`), which the SDK caches by statement text and plan stability captures: keep every value (ids, limits) in positional parameters, never in the statement text, so each query shape stays one prepared statement. The stored layout is persisted user data: keep reads compatible with documents written by earlier releases.
- Credential choice, the JWT authenticator and the collection-setup fallback logic live in `langgraph_checkpointer_couchbase/_connection.py` (no I/O), covered offline by `tests/test_auth.py`.
- JWT needs Couchbase Server 8.5+, for which no Docker image exists yet, so CI covers JWT only offline. To test it live on a local 8.5 cluster you own, use `scripts/jwt_harness.py` (`setup`, `token --export`, `check`, `teardown`; admin credentials from `COUCHBASE_ADMIN_USERNAME`/`COUCHBASE_ADMIN_PASSWORD`). With `COUCHBASE_JWT_TOKEN` set, `tests/test_checkpointer.py` adds JWT cases and `tests/test_jwt.py` runs. Token login over KV needs TLS, so set `CB_CLUSTER='couchbases://localhost?tls_verify=none'`; with `couchbase://` the data service rejects OAUTHBEARER (`Unsupported mechanism`) and connecting fails with `AuthenticationException`. The harness rewrites cluster-wide JWT settings: never run it against a shared cluster, and never commit `.jwt-harness/` or tokens. It saves its recovery state before changing the cluster, so `teardown` can undo a failed setup and can be retried; `tests/test_jwt_harness.py` covers that offline.
- `tests/test_conformance.py` runs LangGraph's `langgraph-checkpoint-conformance` suite (pinned in `ci.yaml`) against both savers (the sync one through a test-only adapter), with fresh collections per capability. Its `SUPPORTED` set lists every implemented capability: all must be detected and pass. `delta_channel_history` and `transcript` (LangGraph's beta `DeltaChannel`/`TranscriptChannel`) are deliberately not implemented. It needs `langgraph-checkpoint` 4.4+, so the floors job skips it. When bumping the pinned suite, run it locally first: new suite releases add tests.
- `tests/agent_e2e_test.py` is the README agent flow and needs the `examples` extra (`pip install -e ".[examples]"`) and `OPENAI_API_KEY`; it is not run in CI.
- Runtime `dependencies` list only what the package imports. Example-only packages go in the `examples` extra.
- Dependencies get floors only, except packages whose API the saver implements or calls directly (`langgraph-checkpoint`, `couchbase`), which are capped below their next major. Raise a cap in a patch release once CI passes on the new major.

## Release Process

Maintainers release this package in two steps:

1. A PR bumps `__version__` in `langgraph_checkpointer_couchbase/__about__.py`.
2. After that PR merges, a maintainer runs the **Publish Package to PyPI** workflow (`.github/workflows/release.yaml`) from the Actions tab on `main`. It builds with hatch, publishes to PyPI, then publishes the draft GitHub release `v<__version__>` (creating the tag on the released commit). Pushing a `v*` tag also triggers it; the tag must match `__version__`.

Agents prepare step 1 only. Do not create tags or releases, and do not dispatch the release or release-notes workflows.

### Release notes

| Piece | What it does |
| --- | --- |
| `.github/workflows/draft-release.yml` | On every push to `main`, regenerates a draft GitHub release for the next version. If `__version__` is already tagged, the draft is named after a placeholder (the next patch, or the stable version after a pre-release) until the version-bump PR merges. Hand edits to the draft are overwritten on the next merge, so edit it just before releasing. |
| `.github/workflows/release.yaml` | Publishes the draft after the PyPI upload, keeping any hand edits. If there is no draft, it creates the release with generated notes. |
| `.github/workflows/release-notes.yml` | Run by hand with an existing `v*` tag to regenerate that release's notes, for example to backfill a release published without notes or after fixing PR labels. It replaces hand edits. |
| `scripts/release-notes.sh` | Builds the notes: GitHub's generated notes for the PRs merged since the previous `v*` tag. `scripts/package-version.sh` reads `__version__`. |
| `.github/release.yml` | Groups the notes by PR label. PRs labelled `skip-changelog` are left out; unlabelled PRs go under "Other changes". |
| `.github/workflows/label-pull-requests.yml` | Labels PRs from their conventional-commit title and changed paths (`.github/labeler.yml`). It only adds labels, so a label corrected by hand stays. |

| Label | Use for | Applied automatically from |
| --- | --- | --- |
| `breaking-change` | Public API, supported Python, or dependency changes users must act on | `!` in the title or a `BREAKING CHANGE:` footer |
| `enhancement` | New functionality | `feat:` title |
| `bug` | Fixes | `fix:` title |
| `testing` | Test suite changes | `test:` title, `tests/**` |
| `ci` | Workflows and release automation | `ci:`/`build:` title, `.github/**`, `scripts/release-notes.sh` |
| `documentation` | Documentation only | `docs:` title, `*.md` |
| `dependencies` | Dependency updates | `deps:` title or a `deps` scope, `pyproject.toml` |
| `skip-changelog` | Chores that should not appear in the notes | `(release)` scope |

The labeler runs on `pull_request` (GitHub blocks `pull_request_target` on public repositories by default). It labels PRs from branches in this repository and skips PRs from forks, which a maintainer labels by hand. The path rules are read from the PR's own commit, so a PR that changes `.github/labeler.yml` is labelled by its own rules.

### Version bumps in dependency upgrade PRs

Any PR that changes `dependencies` or `requires-python` in `pyproject.toml`, or changes code to follow a dependency upgrade, must bump `__version__` in the same PR. The maintainer can then approve, merge, and run the release workflow without a separate bump PR.

- Check the current release first (`https://pypi.org/pypi/langgraph-checkpointer-couchbase/json`) and bump from that version. Never reuse a published version.
- Pick the level with semver:
  - **Major** (`X.0.0`): the release stops working for some current users, for example raising `requires-python` past a Python version the Couchbase Python SDK still supports, moving a dependency floor across a major version, or changing public API in an incompatible way.
  - Dropping a Python version the Couchbase Python SDK no longer supports is not a major change: it goes in whatever release is next. Check the SDK's `requires_python` on PyPI (for example, 3.10 was dropped in 2.2.0 because `couchbase` 4.7+ requires Python 3.11). Still update the import guard in `__init__.py` so older Pythons get a clear error naming the last release that supports them.
  - **Minor** (`x.Y.0`): new backward-compatible features.
  - **Patch** (`x.y.Z`): backward-compatible dependency floor raises and bug fixes.
- For a major bump, fence the incompatibility so users get a clear error instead of a confusing failure: declare it in `pyproject.toml` (`requires-python`, dependency floors, classifiers) and, where install metadata cannot enforce it, add a runtime check with a message that names the requirement.
- Put `Make new Release vX.Y.Z` at the start of the PR title so maintainers can tell release PRs apart (for example `Make new Release v1.0.10: bump langgraph floor`).
- In the PR body, state the old and new version, the bump level and the reason for it, and that a maintainer must run the release workflow after merging.

PRs that only touch CI, docs, or tests do not need a version bump.
