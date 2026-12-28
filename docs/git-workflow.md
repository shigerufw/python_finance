# Git Branching & Pull Request Workflow

This repository uses a strict, lightweight **two-branch Git workflow** (`main`/`master` + `develop`) with Pull Requests for every change.

---

## Permanent Branches

| Branch | Role | Direct Commits? |
|---|---|---|
| **`main`** *(or `master`)* | Last deployed / verified stable release | **Never** — only updated via PR from `develop` |
| **`develop`** | Active development & integration branch | **Never** — only updated via PR from feature branches |

---

## Day-to-Day Workflow

### 1. Start a New Branch from `develop`
Always sync `develop` first and create a descriptive feature/chore/docs branch:

```bash
git checkout develop
git pull origin develop
git checkout -b <type>/<short-description>
```

**Recommended branch prefixes:**
- `feat/` — New lesson notebook(s), toolkit functions, or curriculum module (e.g., `feat/module-01-returns-and-risk`)
- `fix/` — Fixing errors, math bugs, typos, or broken cells in notebooks/docs (e.g., `fix/cppi-floor-calculation`)
- `docs/` — Documentation updates (e.g., `docs/update-curriculum`)
- `chore/` — Repo structure, `.gitignore`, dependencies, tooling updates (e.g., `chore/repo-structure`)

### 2. Commit & Push Your Branch
Keep commits small, atomic, and descriptive:

```bash
git status
git add <files>
git commit -m "<type>: <concise summary>"
git push -u origin <branch-name>
```

### 3. Open a Pull Request into `develop`
Always target `develop` (never `main`/`master`) for regular work:

```bash
gh pr create --base develop --head <branch-name> --title "<Title>" --body "<Summary & verification>"
```

### 4. Release `develop` into the Default Release Branch
Only when all notebooks and checks in `develop` are verified and ready to publish:

```bash
gh pr create --base main --head develop --title "release: <summary>" --body "<Release notes & verification>"
```
*(Replace `--base main` with `--base master` if the repository's default branch is `master`.)*
