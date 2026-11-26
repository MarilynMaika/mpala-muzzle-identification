# How we work together

Two people, one repository. The goals: never lose work, never overwrite each other, and make our progress easy to follow.

## The rules
1. **One task = one GitHub Issue.** Before starting something, open an Issue (or pick one from the board) and assign it to yourself, so we never work on the same thing by accident.
2. **One notebook = one person at a time.** Notebooks are JSON files and are very hard to merge. If you need to change a notebook your teammate is working on, ask first.
3. **Work on a branch, merge with a Pull Request.** `main` always holds working, presentable notebooks.
4. **Commit small and often**, with a clear message (see below).
5. **Update `PROGRESS.md`** at the end of every work session.
6. **Never commit secrets or data:** no API keys, no images, no zips (`.gitignore` blocks most of these).

## Branches
```
main                         ← reviewed, working versions only
week2-step2-yolo             ← one branch per task
week2-step3-baselines
docs-field-protocol
```
Name branches after the task: `week<N>-<short-name>`.

## Commit messages
Start with the area, then say what changed:
```
week2: add YOLO ROI extraction notebook
eda: add morning vs afternoon capture analysis
src: fix letterbox padding in mpala_preprocess
docs: update PROGRESS.md for 26 Nov
```

## Working from Google Colab
**Open a notebook from GitHub:** in Colab, *File → Open notebook → GitHub tab* → tick **Include private repos** → choose the repository and branch → open the notebook.

**Save it back to GitHub:** *File → Save a copy in GitHub* → choose the repository and **your branch** → write a commit message → keep **Include a link to Colab** ticked → OK.

**Before saving:**
- Check that no API key is typed into a cell. Use Colab Secrets (`userdata.get("ROBOFLOW_API_KEY")`).
- Keep the outputs if the run is a "result" run, because the lecturer reads them on GitHub. Clear them (*Edit → Clear all outputs*) if it was a test run.
- GitHub's website rejects files over 25 MB, and git rejects files over 100 MB. Our notebooks with figures are about 9 MB.

## Working from your laptop (GitHub Desktop, optional)
1. Install **GitHub Desktop** and sign in.
2. *File → Clone repository* → choose the repository.
3. *Branch → New branch* before you start a task.
4. Edit files (e.g. Markdown in VS Code or Notepad) → GitHub Desktop shows the changes → write a summary → **Commit** → **Push origin**.
5. On GitHub: **Compare & pull request** → your teammate reviews → **Merge**.
6. Before starting work each day: **Fetch origin → Pull** to get your teammate's changes.

## Pull Request checklist
- [ ] Notebook runs top to bottom (Runtime → Run all) without errors
- [ ] Results cells have their short explanation underneath
- [ ] No API keys, no data files
- [ ] `PROGRESS.md` updated
- [ ] README progress table updated if a stage changed status

## Tracking progress (for us and the lecturer)
- **Milestones:** one per week (*Issues → Milestones → New milestone*: "Week 1", "Week 2", …). Each Issue belongs to one.
- **Project board:** *Projects → New project → Board* with columns **To do / In progress / Done**. Add every Issue; move cards as work progresses.
- **README progress table:** the one-glance summary, updated when a stage finishes.
- **`PROGRESS.md`:** the dated story of the project, with decisions and problems.
