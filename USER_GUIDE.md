# CaPE app user guide

CaPE builds a causal graph, a diagram of which variables directly affect which, from two sources: data you upload
and the judgement of domain experts. It first uses ArrowFM, a pretrained causal-discovery model, to learn many
possible graphs from the data. It then asks experts about
the pairs of variables it is least sure of, and updates its beliefs after every answer.
To learn more about the method, see the [CaPE project page](https://csiro-funml.github.io/CaPE/).

This guide walks through the app in a web browser. To install and start the app, see
[INSTALL.md](INSTALL.md) and [README.md](README.md#running-the-app).

> **Note:** The data in this guide's screenshots and examples is for demonstration only. It is a made-up wellbeing
> dataset generated for this guide. Its variables, values and the links found in it are not real study results and
> say nothing about real causes of wellbeing.

The app has three tabs:

| Tab | Who uses it | What it's for |
| --- | --- | --- |
| **Setup** | Whoever runs the session | Upload data, choose settings, and start a run |
| **Expert** | Domain experts | Answer the system's questions, review any relationship, see and export results |
| **Admin** | The CaPE team | Watch progress, read the activity log and restart the run |

## Contents

1. [Before you start](#before-you-start)
2. [Prepare your data](#prepare-your-data)
3. [Start a run in Setup](#start-a-run-in-setup)
4. [Answer questions in Expert](#answer-questions-in-expert)
5. [Review any relationship yourself](#review-any-relationship-yourself)
6. [Finish and export results](#finish-and-export-results)
7. [Monitor the run in Admin](#monitor-the-run-in-admin)
8. [Troubleshooting](#troubleshooting)

## Before you start

You need a link and a password from whoever runs the app:

- **One shared session:** links end in `/setup`, `/expert` and `/admin`, for example
  `http://127.0.0.1:5173/expert`.
- **One session per user:** each user gets a workspace link such as `http://127.0.0.1:5173/w/3f9a1c2b/setup`.
  Swap the last part for `expert` or `admin` to reach the other tabs of the same workspace.

When you open a link, enter the **app password** and choose **Unlock**. The browser remembers it only for that tab,
so a new tab or window asks again. Admin has a separate admin password and doesn't appear in the navigation until you
open its link.

Keep in mind:

- **Everyone on the same link shares one run.** Any expert's answer updates the model for everybody, and starting
  a new run clears all answers for everyone connected.
- **Anyone with the app password can start a new run.** Setup isn't protected separately, so uploading data,
  restarting discovery or applying new settings from any browser clears everyone's answers. Share the password only
  with people you trust with the run.
- **Runs live in memory.** If the server restarts, the uploaded data and the run are gone and Setup waits for a new
  upload. [Export](#export-files) anything you want to keep. The server still keeps a log of every expert answer
  for the CaPE team.
- Use a recent desktop browser. Expert also works on a phone or tablet, with the question panel at the bottom of
  the screen.

## Prepare your data

Upload one CSV file. Each row is one observation, such as a participant or a day. Each column is one variable,
which becomes a node in the graph. To try the app without data of your own, whoever runs it can make an example
data set and metadata file (see [Example data](README.md#example-data)).

| Requirement | Limit |
| --- | --- |
| Format | UTF-8 text, comma-separated, one header row |
| Rows | 3 to 10,000 observations |
| Columns | 2 to 50 variables, with unique names |
| File size | Up to 10 MiB |

The app prepares the data for you, and shows each step before anything runs:

- **Non-numeric columns are dropped**, such as text IDs or categories like `"male"`/`"female"`. Categories are not
  converted to numbers, so encode them yourself if you need them.
- **Columns with a single value throughout are dropped.**
- **Missing values are filled** with the column's median. Blank cells and `NA`, `N/A`, `NaN`, `null`, `none`
  and `?` all count as missing.
- **Every column is standardised** to mean 0 and standard deviation 1.

Remove **numeric ID columns**, such as participant numbers, before uploading, or leave them out of the metadata file
below. The app can't tell them apart from real measurements and would treat them as a variable.

### Optional: names and descriptions for your variables

A metadata file gives each variable a readable name and a description that experts see when they answer questions.
Name it after the data file with `_metadata` added, for example `wellbeing_study_metadata.csv` for
`wellbeing_study.csv`:

```csv
Column,DAG node,Description
sleep_hrs,Sleep,Average hours of sleep per night.
stress,Stress,"Perceived stress score, 0 to 10."
mood,Mood,"Average daily mood rating, 0 to 10."
```

- `Column` must match a column header in the data file exactly. Capitals count.
- `DAG node` is the name shown in the graph and in questions. A blank keeps the column header.
- `Description` appears under each question, and when you hover over or select a variable.
- **Only the columns listed are used.** Any other column in the data file is left out, which is an easy way to drop
  ID columns.

## Start a run in Setup

Open the Setup tab. The **Next run** panel takes you through three steps. Nothing changes for anyone else until you
choose **Run causal discovery** at the end.

### Step 1: Data

Under **Observational CSV file**, choose your data file. Select the metadata file at the same time, or add it under
**Metadata CSV (optional)**. The files are checked straight away and a **Data preview** appears:

![The Data step after uploading a CSV and its metadata file](docs/images/setup-data.png)

Check that:

- every variable you expect is listed, with the right display label;
- **Missing values filled** looks plausible for each column;
- **Proposed preprocessing** (click to expand) lists every dropped column with its reason, for example
  `participant_id: contains nonnumeric values`.

If the upload fails, the message says why. Fix the file and choose it again, or use **Try again**. Then choose
**Continue to model**.

### Step 2: Model and settings

The discovery model is always **ArrowFM**, a pretrained neural network for causal discovery. It predicts how
likely each direct link is and which variables tend to come first, and the app samples its candidate graphs from
those predictions.

![The Model and settings step, with two settings groups expanded](docs/images/setup-model.png)

The settings are grouped into **Posterior inference**, **Expert evidence** and **Question selection**. Click a group to expand it; each setting has a short explanation underneath. The defaults
suit most sessions. The ones you're most likely to change are:

| Setting | Group | Default | What it does |
| --- | --- | --- | --- |
| **Budget** | Question selection | 40 | How many questions the system asks. Experts can still review any pair themselves after it runs out. |
| **Particles** | Posterior inference | 500 | How many candidate graphs the model keeps. More gives smoother results but makes discovery and each update slower. |
| **Seed** | Posterior inference | 123 | The same data, settings and seed give the same discovery result and the same questions. |
| **Beta Edge** / **Beta Dir** | Expert evidence | 2.94 / 1.47 | How reliable experts are assumed to be, about whether a link exists and about its direction. The defaults mean right 95% of the time; 2.2 / 1.1 means about 90%, and 1.1 / 0.55 about 75%. Higher moves the model more with each answer. |

Choose **Review run**.

### Step 3: Review and run

Check the summary of data, model, budget and particles, then choose **Run causal discovery**. If a run already
exists, the app asks you to confirm first, because **a new run clears every expert's answers**.

Discovery takes a second or two for a few hundred rows. The largest uploads (10,000 rows of 50 variables) can take
about a minute. Every connected browser shows its progress.

### The initial discovery graph

When discovery finishes, Setup shows the model's best guess from the data alone, before any expert input. The links
appear one at a time, strongest first; choose **Replay** to watch again.

![The initial discovery graph](docs/images/discovery.png)

This is a good moment to sanity-check the data. A surprising graph often points to a column that should have been
left out. **Back to setup** lets you change the data or settings and run again. When you're happy, choose
**Continue to Expert**, or send the Expert link to your experts.

## Answer questions in Expert

Before anyone has run discovery, Expert shows **Waiting for a run to start**. It switches to the questions on its
own once a run begins, so experts can open their link early.

![A system question, with Yes chosen and the direction step showing](docs/images/expert-question.png)

The screen has three parts:

- **The bar at the top** shows the dataset, the discovery model and shared progress: questions used and active
  reviews.
- **The graph on the left** shows the model's current beliefs. Darker, thicker links are more likely. The two
  variables in the question are circled in purple, and the dashed line between them is the link being asked about.
- **The panel on the right** holds the current question, followed by **Question budget**, **Still uncertain** and
  **Session reviews**.

**Help**, at the top right, summarises how to answer.

### Answering a question

Each question asks about one pair: *"Does one directly affect the other? Income and Stress"*. The descriptions
from the metadata file appear under the pair.

1. **Is there a direct link between them?**
   - **Yes, one directly affects the other.** A second step then asks which way it goes.
   - **No direct link.** Neither one directly affects the other.
   - **Not sure · skip.** No evidence is added, and you can come back to the pair later.
2. **Which way does it go?** (only after Yes)
   - **A → B** or **B → A**, meaning A directly affects B, or the reverse.
   - **Not sure of the direction**, which records that a link exists and leaves its direction open.
3. Choose **Save answer**, or **Save skip** if you skipped. Choosing an option alone doesn't record anything.

"Direct" means not only through other variables in the graph. If exercise affects mood only by improving sleep,
there is no direct link from exercise to mood, because the path goes Exercise → Sleep → Mood.

Answers are **suggestions**: strong evidence, but not certainty. With the default settings the model assumes an
expert is right 95% of the time, so one answer settles an open question (for example, from 37% to about 94%), but
data that clearly disagree can still leave the pair contested. For something you are certain of, use a
[Must hold](#review-any-relationship-yourself) rule instead. How the model weighs answers, and how this differs
from the code published with the CaPE paper, is described in
[Expert answer model](docs/reference.md#expert-answer-model). Each saved answer or
skip uses one question from the budget. The system picks the question it expects to learn the most from.

### After saving

Your answer stays on screen with its effect underneath:

![The effect of a saved answer, with belief changes expanded](docs/images/expert-answer-saved.png)

- **Effect on the model** says how the number of uncertain pairs and the overall uncertainty changed. Uncertainty
  can go up: an answer that contradicts the data spreads the model's belief across more alternatives.
- **See belief changes** compares the probabilities before and after your answer.
- Links whose probability changed by more than 5 percentage points are drawn in orange on the graph, under
  **Changed by last answer** in the legend. Smaller shifts are normal after any answer and are not marked.

Choose **Continue to next question** when you're ready.

### Reading the graph

- **Question context** shows the pair being asked about and the variables that may be linked to them. **Whole graph**
  shows every variable. Drag the **Less context / More context** slider to show fewer or more of the surrounding
  links.
- Use **+** and **−** to zoom. **Fit** shows all variables again, and **Fit selected pair** zooms to the current pair.
- Hover over a variable to see its description, or click it to keep the description open below the graph.
- A missing or faint link means the model currently thinks it's unlikely, not that it's impossible.

### The side panels

- **Question budget**: questions used and left, and how many of all the variable pairs have a review. The budget is
  usually much smaller than the number of pairs.
- **Still uncertain**: how many pairs the model isn't yet sure about, and how that has changed since discovery. A
  pair counts as settled once the model gives one answer (either direction, or no link) at least 80% belief.
- **Session reviews**: every answer, constraint and skip in this run, with options to edit or remove them (see
  [Changing or removing a review](#changing-or-removing-a-review)).

## Review any relationship yourself

You don't have to wait to be asked. To give your view on any pair:

- click a link, or click two variables one after the other;
- choose **Review another link** and then pick the two variables;
- choose **Search by name**; or
- choose **Open manual review for this pair** under the current question.

The pair opens as a **Manual review** in the right-hand panel. The pair doesn't need a visible link.

![A manual review with Must hold selected](docs/images/manual-review.png)

1. Under **Which relationship fits?**, choose **A → B**, **B → A**, **No direct link**, or **Linked, direction
   unsure**.
2. Under **How should this review be used?**, choose one of:
   - **Suggestion** (the default), which counts as evidence, like an answer to a system question.
   - **Must hold**, which makes it a rule that every candidate graph must follow. Use it for relationships you're
     certain of, such as "age is not caused by anything in this study". **Block a direction** rules out one direction
     only, while allowing the reverse or no link. Saving one takes longer the more answers the run has, so add the
     ones you're sure of early (see [Changing or removing a review](#changing-or-removing-a-review)).
3. Choose **Save suggestion** or **Save constraint**.

Manual reviews never use the question budget, and stay available after it runs out. **Return to system question**
goes back to the question without using it.

Must-hold rules can't contradict each other. For example, rules that would make a cycle
(A → B → C → A) can't be saved, and the message names the cycle. Change or remove one of the rules in the cycle,
or save one of them as a suggestion instead.

### Changing or removing a review

Each pair has at most one active review per run, and any expert on the same link can change it. To change one, open
**Session reviews**, find the pair and choose **Edit**, or select the pair on the graph again. Saving a different
answer replaces the earlier one, and you can also remove a review completely. The Admin activity log keeps the full
history.

> **Warning: changes and Must hold rules get slower as a run goes on.** Changing or removing a review, and saving
> any Must hold rule, makes the app recalculate the model from every answer given so far. With the default settings
> on a typical laptop that takes roughly a second per earlier answer: about half a minute after 40 answers, and up to
> a couple of minutes for a Must hold rule. New answers and new suggestions stay quick.
>
> - **You** see **Updating the graph…** with the time elapsed. Wait for it to finish.
> - **Everyone else on the same link** waits too. Their page may show **Connection interrupted** until it finishes,
>   then reconnects by itself. An answer they save in the meantime may be refused with "The shared session
>   changed"; they should check the question and save it again.
>
> In a live session, add the Must hold rules you're sure of near the start, before many questions are answered,
> and leave larger corrections for a quiet moment.

When the question budget runs out, the panel shows **Guided review complete**, with **Revisit skipped pairs**,
**Review more links** and **Export results**.

## Finish and export results

You don't need to use the whole budget or review every pair. Choose **Finish and see results**, under each
question, or **See final results** when the questions are done.

![The results view](docs/images/results.png)

- **Learned graph**: one complete graph, without cycles, that agrees best with everything the model believes. It
  follows every Must hold rule.
- **Still uncertain**: the pairs the model is least sure about, with the probability of each possibility. Choose
  **Review** to settle one; closing the review brings you back to the results.

Finishing doesn't lock the run. **Continue reviewing** takes you back, and the results update if anyone keeps
reviewing.

### Export files

Choose **Export graph** (beside the graph) or **Export results** to download the current state:

| File | Contents | Use it for |
| --- | --- | --- |
| **DAG adjacency · CSV** | The learned graph as a 0/1 table: rows are causes, columns are the variables they affect | Loading the graph into other analysis tools |
| **Representative DAG · JSON** | The learned graph with labels, descriptions, link probabilities and reviews | Keeping a full record of the result |
| **Probabilities · CSV** | Every pair, with the probability of each direction and of no link, and its current review | Reading in a spreadsheet |
| **Beliefs and reviews · JSON** | A snapshot of everything shown: probabilities, reviews, labels and run details | Archiving the session |

Probabilities show how strongly the model believes a direct link exists, not how big the effect is. Exports
contain no raw data and can't be loaded back into the app to continue a run. If someone changes the run while the
export dialog is open, choose **Refresh export snapshot** to include the change.

## Monitor the run in Admin

Open the Admin link, enter the admin password and choose **Unlock Admin**.

![The top of the Admin dashboard](docs/images/admin.png)

- **Metrics over query rounds**: one chart per measure. Round 0 is the discovery result, and each system answer or
  skip adds a round. Manual reviews appear as diamonds at the current round. Click a point to jump to that entry in
  the activity log.

  | Chart | What it shows |
  | --- | --- |
  | **ESS** | How many candidate graphs still carry real weight. It falls as answers rule graphs out, and recovers when the model resamples. |
  | **Uncertain links** | Pairs with no answer above 80% belief. This should fall as experts answer. |
  | **Entropy** | How unpredictable experts' answers to the remaining pairs are, on average. It doesn't fall to zero, because the model allows for expert mistakes. |
  | **Current EIG** | How much the model expects to learn from its next question. |
  | **Volunteered / revisions** | Manual reviews, changes and removals so far. |
  | **Active judgments** | Reviews currently in force, including Must hold rules. |

- **Current graph probability distribution** shows the model's beliefs, with the current question highlighted.
- **Current run** shows the dataset, discovery model and particles. **Data preprocessing** holds the full
  preprocessing report.
- **Activity log** lists every answer, skip, review, change and removal, with filters and a search box.
  **Review this relationship** opens the pair in Expert.
- **Inference diagnostics** has technical details about each update.
- **Display defaults** sets the weakest link the Expert graph highlights around a question by default. Experts can
  still show more or less for themselves.
- **Restart run** clears every review, rule and question for everyone, and starts again on the same data with the
  same settings. **Change setup** opens Setup to start a run with new data or settings.

## Troubleshooting

| What you see | What to do |
| --- | --- |
| Expert shows **Waiting for a run to start** | Nobody has run discovery yet, or the server restarted. Upload the data and run discovery in Setup. |
| Setup has no data after it worked before | The server restarted, which discards uploads and runs. Upload the data again. |
| The upload is rejected | The message gives the reason: file too large, too few usable numeric columns, a malformed row, or a metadata file that is named wrongly or lists a column twice. The active run is unaffected. |
| A variable is missing from the preview | Expand **Proposed preprocessing** to see why it was dropped. With a metadata file, check that its `Column` value matches the header exactly. |
| Discovery fails with an ArrowFM error | The server can't run ArrowFM: it isn't installed, or it couldn't download its weights. The active run is unaffected. Whoever runs the app can fix it (see [INSTALL.md](INSTALL.md#troubleshooting)). |
| A Must hold review won't save | Together with other Must hold rules it would make a cycle, which the message names. See [Review any relationship yourself](#review-any-relationship-yourself). |
| The graph or question changed without you doing anything | Someone else on the same link answered or changed a review. Everyone on a link shares one run. |
| **Updating the graph…** runs for a minute or more | Someone changed or removed a review, or saved a Must hold rule, late in the run. These take longer the more answers there are. Wait for it to finish (see [Changing or removing a review](#changing-or-removing-a-review)). |
| **Connection interrupted** appears for a while, then goes away | Another expert's change is being applied, and everyone on the link waits until it's done. If an answer you saved meanwhile was refused with "The shared session changed", check the question and save it again. If the message doesn't go away after a few minutes, use **Retry connection** or ask whoever runs the app. |
| Admin isn't in the navigation | Open the Admin link directly and enter the admin password. |
| The page can't connect on a workspace link | The workspace ID in the link is wrong, or the app isn't running. Check the link with whoever runs the app. |
