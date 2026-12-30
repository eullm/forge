# Contributing to EuLLM Forge
### Python (Forge)
- PEP 8, type hints on public functions
- `ruff check` clean
- `pytest` passing
- Docstrings on public functions

### Commits
- Conventional commits: `feat:`, `fix:`, `docs:`, `chore:`, `ci:`, `test:`
- Keep messages concise — explain *why*, not *what*
- One logical change per commit

### Branch naming
- `feat/short-description`
- `fix/short-description`
- `docs/short-description`

## License

EULLM is licensed under [AGPL-3.0-or-later](LICENSE). I3K Technologies Srl
holds the copyright and also offers the software under a separate commercial
licence, so before a pull request can be merged you must agree to the
[Contributor Licence Agreement](CLA.md) by adding one line to your pull
request description:

```
I have read and agree to the Contributor Licence Agreement in CLA.md.
```

Agreeing only that your contribution is "licensed under AGPL-3.0-or-later" is
**not** the same thing and is not sufficient: it is the licence the project
already carries, and it leaves us without the right to include your work in a
commercially licensed build. [CLA.md](CLA.md) sets out what you grant, what
you keep (your own copyright — it is a licence, not an assignment), and why a
`Signed-off-by` line does not cover it. One agreement covers all your future
contributions.

### CLA verification on pull requests

The `cla/verified` status checks the submitter and GitHub-linked authors and
co-authors of all commits targeting main. Only the maintainer account
`primoco` (ID 58369875) is exempt. A maintainer opening a PR cannot sign
for another author. Use the exact statement above on its own line, without
quotes or indentation. Editing the PR description triggers another check.

An existing acceptance can be found through a merged PR in this repository
or a reviewed entry in [the evidence register](.github/cla/records.json).
Both use the numeric account ID and the Git blob of CLA.md. The initial
record documents a Forge contribution before the split. Keep the original
evidence. Search only considers the first 100 matching merged PRs and PR
descriptions can change. If an acceptance is missed or another contributor
needs to sign, ask a maintainer to verify their own declaration and add a
record on main through a separate reviewed PR. Re-run the check by editing
the pending PR. For unknown authors, link the commit email to the correct
GitHub account and update the branch. Never publish private contact details.

Maintainers should review changes to this workflow and register separately.
After merging the workflow and checking a new PR, require `cla/verified`
from GitHub Actions on main and require pull requests to prevent direct
pushes. The check uses GitHub attribution, not cryptographic proof of identity.
