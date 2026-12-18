"""Plain-language report for the department head -> outputs_report_simple/ (refuses to overwrite)."""
import os, re, sys
from docx import Document
from docx.shared import Inches, Pt

OUT = "outputs_report_simple"
if os.path.exists(OUT): sys.exit(f"{OUT} exists - refusing to overwrite")
os.makedirs(OUT)

text = """# Will our servers run out of room? A simple explanation

*LM capacity pilot: 12 servers, Aug 2025 – Jul 2026. Prepared 17 Dec 2026.*

## The short version (30 seconds)
- We looked at 12 servers: 6 **Redis** and 6 **Kafka**.
- **Redis memory is filling up steadily**, by about 1.7 percentage points every month (for example 34% → 35.7%). Four Redis servers are at about 36% now and will reach the **60% limit around September 2027**, about **14 months from now**.
- **Kafka is fine.** Its memory grows very slowly and no Kafka server reaches a limit in the next 2 years.
- **CPU is not a worry today.** Average CPU is 11% or less.
- The **simplest method, a straight line, worked as well as the "smart" AI models**, so we can use something simple and easy to explain.
- **App-wide traffic numbers (RPS/TPS) did not help** predict any single server. We need traffic data per server.

## 1. What problem are we solving?
Today we check servers once a month and ask "how full were they last month?". That is like checking a car's fuel gauge only after the car stops.
We want to look **forward** instead: "**which servers will become too full, and when?**" With that, we can add capacity before there is a problem, not after.

## 2. What data did we use?
One spreadsheet: 12 servers × 12 months (Aug 2025 – Jul 2026). For each server and month we have CPU (average and peak) and memory (average and peak).

| Data | Real | Made up (simulated) to fill gaps |
|---|---|---|
| Server CPU and memory | Dec 2025 – Jul 2026 (8 months) | Aug – Nov 2025 (4 months) |
| RPS (requests per second, whole app) | All 12 months | none |
| TPS (transactions per second, whole app) | Aug – Dec 2025 only | Jan – Jul 2026 |
| Disk usage | 4 months | the rest, so **not used** |

**Important:** RPS and TPS are totals for the whole app, the same number for every server. They can't tell us which server is busy.

## 3. How does the computer "learn"?
We show the computer many examples like this one:

> "REDIS-05 memory was **29.2%** in March, **30.8%** in April, **33.3%** in May. What was it in June?" Answer: **34.7%**.

Each example uses **the last 3 months** to guess **next month**. We also tell it the month of the year and whether it is a special period: **Lebaran**, **Harbolnas** (Nov–Dec sales) or **year-end**.
12 servers × 9 months gives **108 examples**.

We tried two versions:
- **Version A:** server history + calendar only.
- **Version B:** the same, plus app-wide traffic (RPS/TPS).

## 4. Which methods did we try?
Think of them as six different "fortune tellers":

| Method | How it guesses, in plain words |
|---|---|
| **Naive** | "Next month will be the same as this month." The simplest possible guess. Every other method must beat it to be worth using. |
| **Straight line (trend)** | Draws the best straight line through a server's months and extends it. "If it keeps growing like this…" |
| **Holt** | Like the straight line, but pays more attention to recent months. |
| **Ridge** | A formula that looks at all servers together and weighs the last 3 months plus the calendar. |
| **Random Forest** | Asks 200 small decision trees and takes the average answer. |
| **LightGBM** | Builds 100 small decision trees, each one fixing the mistakes of the previous ones. |

The last three are the "machine learning" methods. We did **not** use deep learning or AI neural networks: with only 108 examples they would just memorise the data instead of learning from it.

## 5. How did we test them fairly?
Like a school exam: **study with old months, test with new months.**
- **Study (training):** Nov 2025 – May 2026.
- **Exam (testing):** Jun – Jul 2026, real data the methods had never seen.

We **don't mix up the months randomly**. In real life we always predict the future from the past, so the test must work the same way.
The exam is only 2 months, so we also did **repeated mini-exams**: train up to a month, predict 1–3 months ahead, move forward one month and repeat.

## 6. How do we score them?
| Score | What it means | Good value |
|---|---|---|
| **MAE** (average miss) | On average, how many percentage points the guess was off. MAE 0.75 = off by 0.75% on average. | small |
| **RMSE** | Like MAE, but big misses count extra. | small |
| **MAPE** | The average miss as a % of the real value. | small |
| **R²** | How much of the ups and downs the method explains. 1 = everything, 0 = nothing. | close to 1 |
| **MASE** | Compares the method to "same as last month". Below 1 = better than doing nothing. | below 1 |

## 7. Who won?
| What we predict | Winner | Average miss (MAE) | Better than "same as last month"? |
|---|---|---|---|
| Memory peak | Naive | 0.85 points | it *is* the baseline |
| Memory average | Holt / straight line (tie) | 0.75 points | yes, 15% smaller misses |
| CPU peak | Ridge (version A) | 4.09 points | yes, 39% smaller misses |
| CPU average | Ridge (version A) | 1.07 points | yes, 11% smaller misses |

![Average miss of each method (lower is better). Blue = without traffic, orange = with traffic](outputs_final/comparison/model_comparison.png)

**What this tells us:**
- **For memory, simple wins.** Memory grows smoothly, so a straight line is enough. The fancy methods did not do better.
- **For CPU, Ridge is best,** but CPU peaks jump around a lot, so even the best guess is about 4 points off.
- **Adding traffic (version B) never helped.** Sometimes it made things worse.
- The tree methods (Random Forest, LightGBM) did great on months they had studied but worse on the exam. That means they **memorised instead of learned**, a common problem with small data.
- **The further ahead we predict, the bigger the miss.** That is normal, like a weather forecast.

## 8. Why didn't traffic (RPS/TPS) help?
1. **It's one number for the whole app.** All 12 servers get the same value, so it can't explain why REDIS-05 is fuller than KAFKA-02.
2. **Most of the TPS is made up.** Real TPS exists only for Aug – Dec 2025. Most of those months also have made-up server data, so the real TPS and real server data overlap in just **one month** (Dec 2025).
3. **RPS is real but doesn't move with memory.** Over the 8 real months the link between RPS and Redis memory is about **zero** (0.03 on a scale from -1 to 1).

**Lesson:** to use traffic, we need **real traffic per server**.

## 9. What is a "trend"?
Draw the dots of a server's memory, month by month, then lay a ruler through them so it is as close to all the dots as possible. That ruler line is the **trend**.
- **How steep the line is (the slope)** = how much memory grows each month. REDIS-05: **+1.78 points per month**.
- **Extend the ruler** until it reaches the 60% line, and you get the month the server will be full **if it keeps growing the same way**.

![REDIS-05 memory: black = real, red dashed = straight-line trend, green = best AI method (6 months), dotted red = 60% limit](outputs_final/comparison/ml_vs_trend_REDIS.png)

## 10. When will servers hit the limit?
Limits used: **memory 60%**, **CPU 50%**. Both are still to be confirmed.

**Colour rule:**
- 🔴 **RED:** hits the limit within 6 months. Act now.
- 🟡 **YELLOW:** 7–12 months. Plan the purchase or upgrade.
- 🟢 **GREEN:** more than 12 months. **This does NOT mean "never"**; it means "not in the next year".

**All servers are GREEN today, but 15 of 48 checks still reach their limit within 2 years** (straight-line trend):

| Server | What | Reaches limit | Months from now (Jul 2026) |
|---|---|---|---|
| REDIS-01, 02, 04, 05 | Memory (60%) | Sep 2027 | 14 |
| REDIS-05 | CPU peak (50%) | Feb 2028 | 19 |
| REDIS-02, 04 | CPU peak (50%) | Mar 2028 | 20 |
| REDIS-06 | Memory | Apr – May 2028 | 21 – 22 |
| REDIS-03 | Memory | Jul 2028 | 24 |
| All Kafka | anything | not within 2 years | – |

The first Redis servers will turn **YELLOW around September 2026**, when only 12 months are left.

![Runway board using the straight-line trend. Each box: value now, month it crosses the limit, growth per month](outputs_runway_boards/runway_board_trend.png)

**Why not use the "Naive" board?** Naive always says "same as now", so it can never predict a server filling up. Its board is all green with no dates. Naive is useful for scoring the other methods, not for warnings.

## 11. How sure are we? (honest limits)
- Only **8 months of real** server data; 4 months were made up.
- The exam was only **2 months** long.
- Predictions get less accurate the further ahead they go. Treat "Sep 2027" as **"around late 2027, if growth continues"**, not an exact date.
- The AI methods tend to **flatten out** over long periods, so for long-range warnings we rely on the straight line.
- The 50% / 60% limits are not confirmed yet.

## 12. What we need next (3 months)
1. Run this on **all ~220 servers**.
2. Get **3 years of history**, so the methods can learn seasons like Lebaran and Harbolnas.
3. Get **disk usage per drive** and **traffic per server**.
4. Build a proper **traffic forecast**.
5. Make a **monthly dashboard** with the RED / YELLOW / GREEN board, updated automatically.

## Likely questions from the department head
- **"Is AI better than a simple line?"** Not for memory, with this little data. For CPU, Ridge helps a bit. With more servers and more history, AI may help more.
- **"So nothing is urgent?"** Correct for the next 12 months. But Redis memory needs a plan **within the next year**, because 4 servers reach 60% around Sep 2027.
- **"Why does traffic not matter?"** It probably does matter, but our traffic data is app-wide and mostly made up, so we can't prove it yet.
- **"How wrong can the prediction be?"** For memory, about 0.75 points per month on average. Over a year or more, the error can be several months either way.
"""
open(f"{OUT}/mid_review_report_simple.md", "w", encoding="utf-8").write(text)

doc = Document()
st = doc.styles["Normal"]; st.font.name = "Calibri"; st.font.size = Pt(11)
def runs(par, s):
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)", s):
        if not part: continue
        if part.startswith("**"): r = par.add_run(part[2:-2]); r.bold = True
        elif part.startswith("*"): r = par.add_run(part[1:-1]); r.italic = True
        elif part.startswith("`"): r = par.add_run(part[1:-1]); r.font.name = "Consolas"
        else: par.add_run(part)
lines = text.split("\n"); i = 0
while i < len(lines):
    ln = lines[i]
    if ln.startswith("# "): doc.add_heading(ln[2:], 0)
    elif ln.startswith("## "): doc.add_heading(ln[3:], 1)
    elif ln.startswith("!["):
        cap, path = re.match(r"!\[(.*)\]\((.*)\)", ln).groups()
        doc.add_picture(path, width=Inches(6.3)); c = doc.add_paragraph(); r = c.add_run(cap); r.italic = True; r.font.size = Pt(9)
    elif ln.startswith("|"):
        rows = []
        while i < len(lines) and lines[i].startswith("|"):
            if not re.match(r"^\|[-| ]+\|$", lines[i]): rows.append([c.strip() for c in lines[i].strip("|").split("|")])
            i += 1
        tb = doc.add_table(rows=len(rows), cols=len(rows[0])); tb.style = "Light Grid Accent 1"
        for ri, row in enumerate(rows):
            for ci, val in enumerate(row):
                cell = tb.cell(ri, ci); cell.text = ""; p = cell.paragraphs[0]; runs(p, val)
                for r in p.runs: r.font.size = Pt(9.5); r.bold = r.bold or ri == 0
        doc.add_paragraph(); continue
    elif ln.startswith("> "): p = doc.add_paragraph(style="Intense Quote"); runs(p, ln[2:])
    elif ln.startswith("- "): runs(doc.add_paragraph(style="List Bullet"), ln[2:])
    elif re.match(r"^\d+\. ", ln): runs(doc.add_paragraph(style="List Number"), re.sub(r"^\d+\. ", "", ln))
    elif ln.strip(): runs(doc.add_paragraph(), ln)
    i += 1
doc.save(f"{OUT}/mid_review_report_simple.docx")
print("ok")
